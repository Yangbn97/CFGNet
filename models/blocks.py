import torch
import torch.nn as nn
import torch.nn.functional as F


def init_kaiming(module: torch.nn.Module):
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm, nn.BatchNorm1d)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def sobel_grad(x: torch.Tensor) -> torch.Tensor:
    """Compute Sobel gradient magnitudes for a single-channel tensor [B, 1, H, W]."""
    kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=x.dtype, device=x.device).view(1,1,3,3)
    ky = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=x.dtype, device=x.device).view(1,1,3,3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx*gx + gy*gy + 1e-12)


class SobelHF(nn.Module):
    """Use fixed Sobel kernels for high-frequency edge guidance."""
    def __init__(self):
        super().__init__()
        kernel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32).view(1,1,3,3)
        kernel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer("kx", kernel_x)
        self.register_buffer("ky", kernel_y)
    def forward(self, x_gray):
        gx = F.conv2d(x_gray, self.kx, padding=1)
        gy = F.conv2d(x_gray, self.ky, padding=1)
        g  = torch.sqrt(gx*gx + gy*gy + 1e-6)
        return g


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=1, s=1, p=0, bias=False, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=bias, groups=groups)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.apply(init_kaiming)
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class FullResolutionRefiner(nn.Module):
    """Refine upsampled segmentation logits using the full-resolution input image."""
    def __init__(self, in_ch_image=3, in_ch_logits=6, mid=64, k=3):
        super().__init__()
        self.to_gray = nn.Conv2d(in_ch_image, 1, 1, bias=False)
        with torch.no_grad():

            self.to_gray.weight.data[:] = 1.0 / in_ch_image
        self.to_gray.requires_grad_(False)

        self.hf = SobelHF()
        self.fuse = nn.Sequential(
            ConvBNReLU(in_ch_logits + 1 + 1, mid, k, 1, k//2),
            ConvBNReLU(mid, mid, k, 1, k//2, groups=1),
            ConvBNReLU(mid, mid, k, 1, k//2, groups=1),
        )
        self.out = nn.Conv2d(mid, in_ch_logits, 1)
        self.apply(init_kaiming)

    def forward(self, image, logits_up):
        gray = self.to_gray(image)
        edge = self.hf(gray)
        x = torch.cat([logits_up, gray, edge], dim=1)
        x = self.fuse(x)
        delta = self.out(x)
        return logits_up + delta


class ContrastContextGatingModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        """CCGM combines local contrast, contextual features, and spatial gating."""
        super().__init__()

        self.in_channels = in_channels
        self.mid_channels = out_channels // 2

        self.local_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.context_branch = nn.Sequential(
            nn.Conv2d(in_channels, self.mid_channels, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(self.mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.mid_channels, self.mid_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(self.mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.mid_channels, self.mid_channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(self.mid_channels),
            nn.ReLU(inplace=True)
        )

        self.fusion_conv = nn.Conv2d(in_channels + self.mid_channels, out_channels, kernel_size=1)

        self.gate = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):

        smooth_feat = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

        high_freq_feat = x - smooth_feat

        local_feat = self.local_conv(high_freq_feat)

        context_feat = self.context_branch(x)

        concat_feat = torch.cat([local_feat, context_feat], dim=1)
        fused = self.fusion_conv(concat_feat)

        attention = self.gate(fused)
        out = fused * attention

        return out + self.shortcut(x)


class PredictionGuidedGating(nn.Module):
    def __init__(self, in_ch_coarse, in_ch_fine, out_ch, hidden_ch=128):
        super().__init__()

        self.coarse_proj = nn.Conv2d(in_ch_coarse, hidden_ch, 1)
        self.fine_proj = nn.Conv2d(in_ch_fine, hidden_ch, 1)

        # Retain these registered weights for compatibility with research checkpoints.
        self.fine_gating = nn.Sequential(
            nn.Conv2d(hidden_ch, 1, 1, bias=False),
            nn.Sigmoid()
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_ch * 2 + 1, hidden_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.ReLU(inplace=True) ,
            nn.Conv2d(hidden_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        self.enhance = ContrastContextGatingModule(in_channels=out_ch, out_channels=out_ch)

        self.pred_head = nn.Conv2d(out_ch, 1, 1)

    def dilate_mask(self, mask, kernel_size=3):
        """Dilate a spatial mask with max pooling to preserve target boundaries and nearby context."""
        pad = kernel_size // 2
        return F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)

    def forward(self, coarse_feat, coarse_logits, fine_feat):
        """
        coarse_logits: [B, 1, H/s, W/s] -> preceding coarse prediction
        fine_feat: [B, C_fine, H/(s/2), W/(s/2)]
        """

        target_size = fine_feat.shape[-2:]

        up_logits = F.interpolate(coarse_logits, size=target_size, mode='bilinear')
        up_coarse_feat = F.interpolate(self.coarse_proj(coarse_feat), size=target_size, mode='bilinear')

        # LocalMax gating: use the preceding prediction as spatial evidence.
        probability = torch.sigmoid(up_logits)

        # Construct a hard spatial mask without backpropagating through its threshold.
        with torch.no_grad():
            B = probability.shape[0]

            # Each image uses its own maximum foreground probability.
            max_vals = probability.view(B, -1).max(dim=1)[0].view(B, 1, 1, 1)
            thr = max_vals * 0.9  # Fixed LocalMax ratio used in the paper.

            # Keep the original 0.1 floor to suppress weak background responses.
            thr = torch.clamp(thr, min=0.1)

            gate = (probability > thr).float()

            # Expand the selected region with the original 5x5 dilation.
            dilated_coarse_gate = self.dilate_mask(gate, kernel_size=5)

        fine_feat_proj = self.fine_proj(fine_feat)

        # Propagate fine features only within the LocalMax-guided region.
        masked_fine_feat = fine_feat_proj * dilated_coarse_gate

        cat_feat = torch.cat([masked_fine_feat, up_coarse_feat, up_logits], dim=1)

        fused = self.fusion(cat_feat)

        fused = self.enhance(fused)

        delta_logits = self.pred_head(fused)

        new_logits = up_logits + delta_logits

        return new_logits, fused
