import os
from skimage import measure
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch
import torch.nn.functional as F
import json
from collections import OrderedDict
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_ckpt(state: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def append_txt(path: str, line: str):
    ensure_dir(str(Path(path).parent))
    with open(path, "a", encoding="utf-8") as f:
        f.write(line.rstrip("\n") + "\n")


def append_jsonl(path: str, obj: dict):
    ensure_dir(str(Path(path).parent))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


@torch.no_grad()
def _denorm_img(img_chw: torch.Tensor) -> np.ndarray:
    mean_t = torch.tensor(IMAGENET_DEFAULT_MEAN, dtype=img_chw.dtype, device=img_chw.device).view(3, 1, 1)
    std_t = torch.tensor(IMAGENET_DEFAULT_STD, dtype=img_chw.dtype, device=img_chw.device).view(3, 1, 1)
    x = (img_chw * std_t + mean_t).clamp(0, 1)
    return x.permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def save_vis_triplet(imgs, masks, logits, save_path, img_paths=None):
    """
    imgs  : [B,3,H,W] normalized
    masks : [B,H,W]
    logits: either tensor [B,C,H,W] (final logits) or the full out dict {"logits":..., "aux": {...}}

    Layout (2 rows x 5 cols):
      Row 1: Image  |  GT (orig)  |  GT_1/4  |  GT_1/8  |  GT_1/16
      Row 2: (blank)|  Pred(final)|  Prob_1/4 |  Prob_1/8 |  Prob_1/16

    GT at each scale is produced identically to CFGNet.compute_loss:
      s16: avg_pool2d(kernel_size=16, stride=16)
      s8:  interpolate to H/8, nearest
      s4:  interpolate to H/4, nearest

    """
    B = imgs.shape[0]

    if masks.ndim == 4 and masks.shape[1] == 1:
        masks2 = masks[:, 0]
    else:
        masks2 = masks

    for i in range(B):
        img_np = _denorm_img(imgs[i].detach().float())
        gt = masks2[i].detach().cpu().numpy()
        H_orig, W_orig = img_np.shape[:2]

        gt_t = torch.from_numpy(gt).float().unsqueeze(0).unsqueeze(0)

        gt_s16 = F.avg_pool2d(gt_t, kernel_size=16, stride=16, padding=0)

        gt_s8 = F.interpolate(gt_t, size=(H_orig // 8, W_orig // 8), mode='nearest')
        gt_s4 = F.interpolate(gt_t, size=(H_orig // 4, W_orig // 4), mode='nearest')

        gt_s16_up = F.interpolate(gt_s16, size=(H_orig, W_orig), mode='nearest')[0, 0].numpy()
        gt_s8_up = F.interpolate(gt_s8, size=(H_orig, W_orig), mode='nearest')[0, 0].numpy()
        gt_s4_up = F.interpolate(gt_s4, size=(H_orig, W_orig), mode='nearest')[0, 0].numpy()

        auxdict = {}
        if isinstance(logits, dict):
            out = logits
            final_logits = out.get('logits')
            auxdict = out.get('aux', {}) or {}
        else:
            final_logits = logits

        prob_final = None
        if final_logits is not None:
            prob_final = torch.sigmoid(final_logits[i:i+1])[0, 0].detach().cpu().numpy()

        aux_probs = {}
        for k in ['s16', 's8', 's4']:
            m = auxdict.get(k)
            if not isinstance(m, torch.Tensor):
                aux_probs[k] = None
                continue

            if m.ndim == 4 and m.shape[1] > 1:
                m_ch = m[i:i+1, 1:2] if m.shape[1] == 2 else m[i:i+1, :1]
            elif m.ndim == 3:
                m_ch = m[i:i+1].unsqueeze(1)
            else:
                m_ch = m[i:i+1, :1]
            m_prob = torch.sigmoid(m_ch)

            m_up = F.interpolate(m_prob, size=(H_orig, W_orig), mode='bilinear', align_corners=True)
            aux_probs[k] = m_up[0, 0].detach().cpu().numpy()

        n_cols = 5
        fig, axs = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))

        axs[0, 0].imshow(img_np)
        axs[0, 0].set_title('Image', fontsize=10, pad=6)
        axs[0, 0].axis('off')

        axs[0, 1].imshow((gt > 0).astype(np.uint8), cmap='gray')
        axs[0, 1].set_title('GT', fontsize=10, pad=6)
        axs[0, 1].axis('off')

        axs[0, 2].imshow(gt_s4_up.astype(np.uint8), cmap='gray')
        axs[0, 2].set_title('GT 1/4', fontsize=10, pad=6)
        axs[0, 2].axis('off')

        axs[0, 3].imshow(gt_s8_up.astype(np.uint8), cmap='gray')
        axs[0, 3].set_title('GT 1/8', fontsize=10, pad=6)
        axs[0, 3].axis('off')

        axs[0, 4].imshow(gt_s16_up, cmap='gray', vmin=0, vmax=1)
        axs[0, 4].set_title('GT 1/16', fontsize=10, pad=6)
        axs[0, 4].axis('off')

        axs[1, 0].axis('off')

        if prob_final is not None:
            axs[1, 1].imshow(prob_final, cmap='hot', vmin=0, vmax=1)
            axs[1, 1].set_title('Pred (final)', fontsize=10, pad=6)
        axs[1, 1].axis('off')

        if aux_probs.get('s4') is not None:
            axs[1, 2].imshow(aux_probs['s4'], cmap='hot', vmin=0, vmax=1)
            axs[1, 2].set_title('Prob 1/4', fontsize=10, pad=6)
        axs[1, 2].axis('off')

        if aux_probs.get('s8') is not None:
            axs[1, 3].imshow(aux_probs['s8'], cmap='hot', vmin=0, vmax=1)
            axs[1, 3].set_title('Prob 1/8', fontsize=10, pad=6)
        axs[1, 3].axis('off')

        if aux_probs.get('s16') is not None:
            axs[1, 4].imshow(aux_probs['s16'], cmap='hot', vmin=0, vmax=1)
            axs[1, 4].set_title('Prob 1/16', fontsize=10, pad=6)
        axs[1, 4].axis('off')

        plt.tight_layout(pad=1.5)

        if img_paths is not None:
            img_path = img_paths[i]
            base_name = os.path.splitext(os.path.basename(img_path))[0] + ".png"
            save_path_i = os.path.join(save_path, base_name) if os.path.isdir(save_path) or save_path.endswith(os.sep) else os.path.join(os.path.dirname(save_path), base_name)
        else:
            save_path_i = save_path
            if B > 1:
                base, ext = os.path.splitext(save_path)
                save_path_i = f"{base}_b{i}{ext}"

        ensure_dir(str(Path(save_path_i).parent))
        plt.savefig(save_path_i, dpi=450)
        plt.close(fig)


def cal_Pd_Fa_np(pred_bin_2d: np.ndarray, gt_bin_2d: np.ndarray, dist_thr: float = 3.0):
    """
    pred_bin_2d / gt_bin_2d: 2D numpy array, foreground=1(or 255), background=0
    returns: target, FA_pixels, PD
    """
    pred_lab = measure.label(pred_bin_2d.astype(np.uint8), connectivity=2)
    pred_props = list(measure.regionprops(pred_lab))

    gt_lab = measure.label(gt_bin_2d.astype(np.uint8), connectivity=2)
    gt_props = list(measure.regionprops(gt_lab))

    target = len(gt_props)

    image_area_total = [p.area for p in pred_props]
    image_area_match = []
    distance_match = []

    pred_unmatched = pred_props.copy()

    for g in gt_props:
        centroid_g = np.array(g.centroid, dtype=np.float32)
        for m, p in enumerate(pred_unmatched):
            centroid_p = np.array(p.centroid, dtype=np.float32)
            distance = np.linalg.norm(centroid_p - centroid_g)
            if distance < dist_thr:
                distance_match.append(distance)
                image_area_match.append(p.area)
                del pred_unmatched[m]
                break

    FA = float(np.sum(image_area_total) - np.sum(image_area_match))
    PD = int(len(distance_match))
    return int(target), FA, PD


def calc_prf_from_masks(pred_bin_2d: np.ndarray, gt_bin_2d: np.ndarray, eps: float = 1e-8):
    """
    pred_bin_2d / gt_bin_2d: HxW, {0,1}
    return: TP, FP, FN, TN, Precision, Recall, F1
    """
    pred = pred_bin_2d.astype(np.uint8)
    gt = gt_bin_2d.astype(np.uint8)

    TP = int(((pred == 1) & (gt == 1)).sum())
    FP = int(((pred == 1) & (gt == 0)).sum())
    FN = int(((pred == 0) & (gt == 1)).sum())
    TN = int(((pred == 0) & (gt == 0)).sum())

    Precision = TP / (TP + FP + eps)
    Recall = TP / (TP + FN + eps)
    F1 = 2.0 * Precision * Recall / (Precision + Recall + eps)

    return TP, FP, FN, TN, float(Precision), float(Recall), float(F1)


def load_ckpt(pre_weight, model):
    new_pre_weight = OrderedDict()

    model_dict = model.state_dict()
    new_model_dict = OrderedDict()

    for k, v in pre_weight.items():
        new_k = k.replace('module.', '') if 'module' in k else k
        new_pre_weight[new_k] = v
    for k, v in model_dict.items():
        new_k = k.replace('module.', '') if 'module' in k else k
        new_model_dict[new_k] = v

    pre_weight = new_pre_weight
    pretrained_dict = {}
    t_n = 0
    v_n = 0
    unmatched_keys = []
    for k, v in pre_weight.items():
        t_n += 1
        if k in new_model_dict and v.shape == new_model_dict[k].shape:

            v_n += 1
            pretrained_dict[k] = v

        else:
            unmatched_keys.append(k)

    print(f'{v_n}/{t_n} weights have been loaded!')
    print('Unmatched keys in state_dict:', unmatched_keys)
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    return model
