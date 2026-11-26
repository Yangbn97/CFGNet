import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import cv2
from data_loader.dataset import build_loader
from data_loader import dataset_nuaa_sirst
from models.model_factory import create_model, resolve_aux_weights
from util.tools import ensure_dir, append_txt, _denorm_img, cal_Pd_Fa_np, calc_prf_from_masks


def parse_args():
    ap = argparse.ArgumentParser('CFGNet inference')

    ap.add_argument("--root", type=str, default='datasets/IRSTD-1k')
    ap.add_argument("--val_list", type=str, default='datasets/IRSTD-1k/img_idx/test.txt')
    ap.add_argument("--val_img_dir", type=str, default="images")
    ap.add_argument("--val_mask_dir", type=str, default="masks")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=4)

    ap.add_argument("--pretrain_path", type=str, default='')
    ap.add_argument("--resume", type=str, default='',
                    help="Path to full model checkpoint (.pth)")

    ap.add_argument("--compute_metrics", action="store_true", default=False,
                    help="Compute IoU/nIoU/Pd/Fa/F1 (requires mask labels)")
    ap.add_argument("--vis_mode", type=str, default='none',
                    choices=['none', 'first_batch', 'all'],
                    help="Visualization mode: none | first_batch | all")
    ap.add_argument("--save_dir", type=str, default=r"./infer_results")
    ap.add_argument("--amp", action="store_true", default=False)


    return ap.parse_args()


def setup_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def run_inference(model, loader, device, args):
    """
    Returns:
        results: list of dicts, one per sample, with keys:
            'img_path', 'logits' (raw), 'prob' [H,W], 'pred_bin' [H,W]
            (+ 'gt' [H,W], 'mask_path' if masks are available)
    """
    model.eval()
    results = []

    has_masks = False
    for batch in tqdm(loader, ncols=120, desc="Infer"):
        imgs = batch["image"].to(device, non_blocking=True)
        img_paths = batch.get("img_path", None)

        masks = batch.get("mask", None)
        if masks is not None:
            has_masks = True
            masks = masks.to(device, non_blocking=True)
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)

        with torch.autocast(device_type=device.type, enabled=args.amp):
            out = model(imgs)

        logits = out["logits"]
        prob = torch.sigmoid(logits)
        pred_bin = (prob > 0.5).float()

        B = imgs.shape[0]
        for i in range(B):
            sample = {
                "img_path": img_paths[i] if img_paths else None,
                "logits": logits[i:i+1].cpu(),
                "prob": prob[i, 0].cpu().numpy(),
                "pred_bin": pred_bin[i, 0].cpu().numpy().astype(np.uint8),
            }
            if masks is not None:
                sample["gt"] = masks[i, 0].cpu().numpy().astype(np.uint8)
                sample["mask_path"] = batch.get("mask_path", [None])[i] if batch.get("mask_path") else None
            results.append(sample)

    return results, has_masks


def compute_metrics_from_results(results):
    """Compute IoU, nIoU, Pd, Fa, F1 from accumulated per-sample data."""
    total_inter, total_union = 0.0, 0.0
    niou_sum, niou_n = 0, 0
    target_all, FA_all, PD_all = 0, 0.0, 0
    all_pixel = 0
    TP_all, FP_all, FN_all, TN_all = 0, 0, 0, 0

    for r in results:
        if "gt" not in r:
            continue
        pred = r["pred_bin"]
        gt = r["gt"]
        H, W = gt.shape

        inter = (pred & gt).sum()
        union = (pred | gt).sum()
        total_inter += inter
        total_union += union
        iou = inter / max(1.0, union) if union > 0 else 1.0
        niou_sum += iou
        niou_n += 1
        all_pixel += H * W

        target, FA, PD = cal_Pd_Fa_np(pred, gt, dist_thr=3.0)
        target_all += target
        FA_all += FA
        PD_all += PD

        TP, FP, FN, TN, _, _, _ = calc_prf_from_masks(pred, gt)
        TP_all += TP
        FP_all += FP
        FN_all += FN
        TN_all += TN

    eps = 1e-8
    metrics = {
        "IoU": total_inter / max(1.0, total_union),
        "nIoU": niou_sum / max(1, niou_n),
        "Pd": (PD_all / target_all) if target_all > 0 else 0.0,
        "Fa_1e6": (FA_all / all_pixel) * 1e6 if all_pixel > 0 else 0.0,
        "Precision": TP_all / (TP_all + FP_all + eps),
        "Recall": TP_all / (TP_all + FN_all + eps),
    }
    metrics["F1"] = 2.0 * metrics["Precision"] * metrics["Recall"] / (metrics["Precision"] + metrics["Recall"] + eps)
    return metrics


def _make_scale_gts(gt_np):
    """Generate GT maps at s4/s8/s16 matching compute_loss logic."""
    gt_t = torch.from_numpy(gt_np).float().unsqueeze(0).unsqueeze(0)
    H, W = gt_np.shape
    gt_s16 = F.avg_pool2d(gt_t, kernel_size=16, stride=16, padding=0)
    gt_s8 = F.interpolate(gt_t, size=(H // 8, W // 8), mode='nearest')
    gt_s4 = F.interpolate(gt_t, size=(H // 4, W // 4), mode='nearest')
    return {
        's16': gt_s16,
        's8':  gt_s8,
        's4':  gt_s4,
    }


def _get_aux_probs(auxdict, idx, H_orig, W_orig):
    """Extract s16/s8/s4 probability maps upsampled to original size."""
    probs = {}
    for k in ['s16', 's8', 's4']:
        m = auxdict.get(k)
        if not isinstance(m, torch.Tensor):
            probs[k] = None
            continue
        if m.ndim == 4 and m.shape[1] > 1:
            m_ch = m[idx:idx+1, 1:2] if m.shape[1] == 2 else m[idx:idx+1, :1]
        elif m.ndim == 3:
            m_ch = m[idx:idx+1].unsqueeze(1)
        else:
            m_ch = m[idx:idx+1, :1]
        m_prob = torch.sigmoid(m_ch)
        m_up = F.interpolate(m_prob, size=(H_orig, W_orig), mode='bilinear', align_corners=True)
        probs[k] = m_up[0, 0].detach().cpu().numpy()
    return probs


def compute_sample_iou(pred_bin, gt):
    inter = (pred_bin & gt).sum()
    union = (pred_bin | gt).sum()
    return inter / max(1.0, union) if union > 0 else 1.0


def _to_uint8(x):
    """Clip to [0,1] and scale to uint8 [0,255]."""
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def _make_panel(img_2d, panel_h, panel_w, is_color=False, is_prob=False):
    """
    Resize a 2D image into a fixed-size panel.
    Returns BGR uint8 array of shape (panel_h, panel_w, 3).
    - is_color: input is already a 3-channel RGB image
    - is_prob: input is a 1-channel probability map → apply HOT colormap
    """
    img_resized = cv2.resize(img_2d.astype(np.float32), (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
    if is_color:

        panel = cv2.cvtColor(_to_uint8(img_resized), cv2.COLOR_RGB2BGR)
    elif is_prob:
        panel = cv2.applyColorMap(_to_uint8(img_resized), cv2.COLORMAP_HOT)
    else:

        gray = _to_uint8(img_resized)
        panel = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return panel


@torch.no_grad()
def save_comparison_figure(img_np, gt_np, prob_final, aux_probs, scale_gts, sample_iou, save_path):
    """
    2×5 comparison figure using OpenCV (paper-ready).
    Row 1: Image | GT | GT_1/4 | GT_1/8 | GT_1/16
    Row 2: (blank) | Pred(final prob) | Prob_1/4 | Prob_1/8 | Prob_1/16
    """
    H_orig, W_orig = img_np.shape[:2]

    gt_s4_up = F.interpolate(scale_gts['s4'], size=(H_orig, W_orig), mode='nearest')[0, 0].numpy()
    gt_s8_up = F.interpolate(scale_gts['s8'], size=(H_orig, W_orig), mode='nearest')[0, 0].numpy()
    gt_s16_up = F.interpolate(scale_gts['s16'], size=(H_orig, W_orig), mode='nearest')[0, 0].numpy()

    PH, PW = 256, 256
    GAP = 4
    TITLE_H = 28
    HEADER_H = 36
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.5
    FONT_THICK = 1
    TEXT_COLOR = (255, 255, 255)

    BG = (45, 45, 45)

    n_cols = 5
    n_rows = 2
    canvas_w = n_cols * PW + (n_cols - 1) * GAP
    canvas_h = HEADER_H + n_rows * (TITLE_H + PH) + (n_rows - 1) * GAP
    canvas = np.full((canvas_h, canvas_w, 3), BG, dtype=np.uint8)

    panels_r0 = [
        ('Image',      _make_panel(img_np, PH, PW, is_color=True)),
        ('GT',         _make_panel(gt_np, PH, PW)),
        ('GT 1/4',     _make_panel(gt_s4_up, PH, PW)),
        ('GT 1/8',     _make_panel(gt_s8_up, PH, PW)),
        ('GT 1/16',    _make_panel(gt_s16_up, PH, PW)),
    ]

    blank_panel = np.full((PH, PW, 3), BG, dtype=np.uint8)
    panels_r1 = [
        ('',           blank_panel),
        ('Pred (final)', _make_panel(prob_final, PH, PW, is_prob=True) if prob_final is not None else blank_panel),
    ]
    for key in ['s4', 's8', 's16']:
        p = aux_probs.get(key)
        panel = _make_panel(p, PH, PW, is_prob=True) if p is not None else blank_panel
        panels_r1.append((f'Prob {key}', panel))

    for col_idx in range(n_cols):
        x0 = col_idx * (PW + GAP)

        title0, panel0 = panels_r0[col_idx]
        y0 = HEADER_H
        _draw_title(canvas, title0, x0, y0, PW, TITLE_H, FONT, FONT_SCALE, FONT_THICK, TEXT_COLOR)
        canvas[y0 + TITLE_H:y0 + TITLE_H + PH, x0:x0 + PW] = panel0

        title1, panel1 = panels_r1[col_idx]
        y1 = HEADER_H + TITLE_H + PH + GAP
        _draw_title(canvas, title1, x0, y1, PW, TITLE_H, FONT, FONT_SCALE, FONT_THICK, TEXT_COLOR)
        canvas[y1 + TITLE_H:y1 + TITLE_H + PH, x0:x0 + PW] = panel1

    iou_text = f"IoU = {sample_iou:.4f}"
    (tw, th), _ = cv2.getTextSize(iou_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    tx = (canvas_w - tw) // 2
    ty = (HEADER_H + th) // 2
    cv2.putText(canvas, iou_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    ensure_dir(os.path.dirname(save_path))
    cv2.imwrite(save_path, canvas)


def _draw_title(canvas, text, x0, y0, pw, th, font, scale, thick, color):
    """Draw centered title text in a title band."""
    if not text:
        return
    (tw, th_text), _ = cv2.getTextSize(text, font, scale, thick)
    tx = x0 + (pw - tw) // 2
    ty = y0 + (th + th_text) // 2
    cv2.putText(canvas, text, (tx, ty), font, scale, color, thick, cv2.LINE_AA)


@torch.no_grad()
def save_scale_views(scale_gts, auxdict, idx, base_name, save_dir,
                     prob_final=None, pred_bin=None):
    """Save per-scale GT + pred (prob HOT + bin) at native res, including original scale — OpenCV."""

    if prob_final is not None:
        cv2.imwrite(os.path.join(save_dir, "scales_pred", f"{base_name}_Pred_1over1_prob.png"),
                    cv2.applyColorMap(_to_uint8(prob_final), cv2.COLORMAP_HOT))
    if pred_bin is not None:
        cv2.imwrite(os.path.join(save_dir, "scales_pred", f"{base_name}_Pred_1over1_bin.png"),
                    pred_bin * 255)

    for key, label in [('s4', '1over4'), ('s8', '1over8'), ('s16', '1over16')]:

        gt_arr = scale_gts[key][0, 0].numpy()
        cv2.imwrite(os.path.join(save_dir, "scales_gt", f"{base_name}_GT_{label}.png"), _to_uint8(gt_arr))

        m = auxdict.get(key)
        if not isinstance(m, torch.Tensor):
            continue
        if m.ndim == 4 and m.shape[1] > 1:
            m_ch = m[idx:idx+1, 1:2] if m.shape[1] == 2 else m[idx:idx+1, :1]
        elif m.ndim == 3:
            m_ch = m[idx:idx+1].unsqueeze(1)
        else:
            m_ch = m[idx:idx+1, :1]
        m_prob = torch.sigmoid(m_ch)[0, 0].detach().cpu().numpy()
        m_bin = (m_prob > 0.5).astype(np.uint8)

        cv2.imwrite(os.path.join(save_dir, "scales_pred", f"{base_name}_Pred_{label}_prob.png"),
                    cv2.applyColorMap(_to_uint8(m_prob), cv2.COLORMAP_HOT))
        cv2.imwrite(os.path.join(save_dir, "scales_pred", f"{base_name}_Pred_{label}_bin.png"),
                    m_bin * 255)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_seed()

    ensure_dir(args.save_dir)

    model = create_model(
        pretrain_path=args.pretrain_path or None,
        aux_weights=resolve_aux_weights(args.root, args.val_list),
    ).to(device)

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state, strict=False)
        print(f"=> Loaded checkpoint: {args.resume}")
    else:
        print(f"[WARN] --resume not found: {args.resume}")

    loader = dataset_nuaa_sirst.build_loader if 'NUAA' in args.val_list else build_loader
    _, val_loader = loader(
        root=args.root, train_list=args.val_list, val_list=args.val_list,
        train_img_dir=args.val_img_dir, train_mask_dir=args.val_mask_dir,
        val_img_dir=args.val_img_dir, val_mask_dir=args.val_mask_dir,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )

    if args.vis_mode == 'first_batch':

        model.eval()
        batch = next(iter(val_loader))
        imgs = batch["image"].to(device)
        masks = batch.get("mask")
        if masks is not None:
            masks = masks.to(device)
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)
        with torch.autocast(device_type=device.type, enabled=args.amp):
            out = model(imgs)

        logits = out["logits"]
        prob = torch.sigmoid(logits)
        pred_bin = (prob > 0.5).float()
        auxdict = out.get("aux", {}) or {}
        img_paths = batch.get("img_path", None)

        B = imgs.shape[0]
        for i in range(B):
            img_np = _denorm_img(imgs[i].detach().float())
            H_orig, W_orig = img_np.shape[:2]

            gt_np = masks[i, 0].cpu().numpy().astype(np.uint8) if masks is not None else np.zeros((H_orig, W_orig), dtype=np.uint8)
            prob_final = prob[i, 0].detach().cpu().numpy()
            pred = pred_bin[i, 0].detach().cpu().numpy().astype(np.uint8)

            scale_gts = _make_scale_gts(gt_np)
            aux_probs = _get_aux_probs(auxdict, i, H_orig, W_orig)
            iou = compute_sample_iou(pred, gt_np)

            base_name = os.path.splitext(os.path.basename(img_paths[i]))[0] if img_paths else f"sample_{i}"
            save_path = os.path.join(args.save_dir, "vis_first_batch", f"{base_name}.png")
            save_comparison_figure(img_np, gt_np, prob_final, aux_probs, scale_gts, iou, save_path)
        print(f"[vis] first-batch visualization saved to {os.path.join(args.save_dir, 'vis_first_batch')}")
        return

    results, has_masks = run_inference(model, val_loader, device, args)

    if args.compute_metrics:
        if not has_masks:
            print("[ERROR] --compute_metrics requires masks, but no mask found in dataset.")
            return
        metrics = compute_metrics_from_results(results)
        line = (
            f"IoU={metrics['IoU']:.4f}  nIoU={metrics['nIoU']:.4f}  "
            f"P={metrics['Precision']:.4f}  R={metrics['Recall']:.4f}  F1={metrics['F1']:.4f}  "
            f"Pd={metrics['Pd']:.4f}  Fa={metrics['Fa_1e6']:.4f}"
        )
        print("\n" + "=" * 60)
        print("  Metrics")
        print("=" * 60)
        print("  " + line)
        print("=" * 60 + "\n")

        log_txt = os.path.join(args.save_dir, "metrics.txt")
        log_json = os.path.join(args.save_dir, "metrics.json")
        append_txt(log_txt, line)
        with open(log_json, 'w') as f:
            json.dump({k: float(v) if not isinstance(v, str) else v for k, v in metrics.items()}, f, indent=2)
        print(f"Metrics saved to {log_txt} / {log_json}")

    if args.vis_mode == 'all':
        comp_dir = os.path.join(args.save_dir, "comparison")
        gt_dir   = os.path.join(args.save_dir, "scales_gt")
        pred_dir = os.path.join(args.save_dir, "scales_pred")
        for d in [comp_dir, gt_dir, pred_dir]:
            ensure_dir(d)

        model.eval()
        print("\n[vis] Saving per-sample visualizations...")
        for batch in tqdm(val_loader, ncols=120, desc="Vis"):
            imgs = batch["image"].to(device)
            with torch.autocast(device_type=device.type, enabled=args.amp):
                out = model(imgs)

            logits = out["logits"]
            prob = torch.sigmoid(logits)
            pred_bin = (prob > 0.5).float()
            auxdict = out.get("aux", {}) or {}
            img_paths = batch.get("img_path", None)
            masks = batch.get("mask")
            if masks is not None:
                if masks.ndim == 3:
                    masks = masks.unsqueeze(1)

            B = imgs.shape[0]
            for i in range(B):
                img_np = _denorm_img(imgs[i].detach().float())
                H_orig, W_orig = img_np.shape[:2]

                gt_np = masks[i, 0].cpu().numpy().astype(np.uint8) if masks is not None else np.zeros((H_orig, W_orig), dtype=np.uint8)
                prob_final = prob[i, 0].detach().cpu().numpy()
                pred = pred_bin[i, 0].detach().cpu().numpy().astype(np.uint8)

                scale_gts = _make_scale_gts(gt_np)
                aux_probs = _get_aux_probs(auxdict, i, H_orig, W_orig)
                iou = compute_sample_iou(pred, gt_np)

                base_name = os.path.splitext(os.path.basename(img_paths[i]))[0] if img_paths else f"sample_{i}"

                save_comparison_figure(img_np, gt_np, prob_final, aux_probs, scale_gts, iou,
                                       os.path.join(comp_dir, f"{base_name}.png"))

                save_scale_views(scale_gts, auxdict, i, base_name, args.save_dir,
                                  prob_final=prob_final, pred_bin=pred)

        print(f"[vis] All samples saved under {args.save_dir}/comparison | scales_gt | scales_pred")


if __name__ == "__main__":
    main()
