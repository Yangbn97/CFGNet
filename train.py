import os
import argparse
import random
import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from data_loader.dataset import build_loader
from data_loader import dataset_nuaa_sirst
from models.model_factory import create_model, resolve_aux_weights
from util.tools import *
from util.efficiency import measure_efficiency


@torch.no_grad()
def evaluate(model, loader, device, use_amp=False):
    """Compute dataset-wide IoU, mean image IoU, precision/recall/F1, and Pd/Fa.
    An image with empty GT and prediction has IoU 1.0. Fa is also reported per million pixels."""
    model.eval()

    total_inter, total_union = 0.0, 0.0
    val_loss_sum, val_n = 0.0, 0

    target_all = 0
    FA_all = 0.0
    PD_all = 0
    all_pixel = 0

    niou_sum = 0.0
    niou_n = 0

    TP_all, FP_all, FN_all, TN_all = 0, 0, 0, 0


    for batch in tqdm(loader, ncols=100, desc="Valid"):
        imgs = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with autocast(enabled=use_amp):
            out = model(imgs)
            loss_dict = model.compute_loss(out, masks)
            loss = loss_dict["loss"]

        val_loss_sum += float(loss.item())
        val_n += 1

        prob = torch.sigmoid(out["logits"])
        pred = (prob > 0.5).float()
        masks = masks[:, None, ...] if masks.ndim == 3 else masks

        inter_img = (pred * masks).sum(dim=(1, 2, 3))
        union_img = (pred + masks).clamp(0, 1).sum(dim=(1, 2, 3))
        total_inter += inter_img.sum().item()
        total_union += union_img.sum().item()

        iou_img = torch.where(union_img > 0, inter_img / union_img, torch.ones_like(union_img))
        niou_sum += iou_img.sum().item()
        niou_n += iou_img.numel()

        pred_cpu = pred.detach().cpu().numpy()
        gt_cpu = masks.detach().cpu().numpy()

        B, _, H, W = pred_cpu.shape
        all_pixel += int(B * H * W)

        for b in range(B):
            pred_2d = pred_cpu[b, 0].astype(np.uint8)
            gt_2d = (gt_cpu[b, 0] > 0.5).astype(np.uint8)

            target, FA, PD = cal_Pd_Fa_np(pred_2d, gt_2d, dist_thr=3.0)
            target_all += target
            FA_all += FA
            PD_all += PD

            TP, FP, FN, TN, _, _, _ = calc_prf_from_masks(pred_2d, gt_2d)
            TP_all += TP
            FP_all += FP
            FN_all += FN
            TN_all += TN

    IoU = total_inter / max(1.0, total_union)
    nIoU = niou_sum / max(1, niou_n)

    Pd = (PD_all / target_all) if target_all > 0 else 0.0
    Fa = (FA_all / all_pixel) if all_pixel > 0 else 0.0

    eps = 1e-8
    Precision = TP_all / (TP_all + FP_all + eps)
    Recall = TP_all / (TP_all + FN_all + eps)
    F1 = 2.0 * Precision * Recall / (Precision + Recall + eps)


    return {
        "IoU": float(IoU),
        "nIoU": float(nIoU),
        "P": f"{Precision:.4f}",
        "R": f"{Recall:.4f}",
        "F1": f"{F1:.4f}",
        "val_loss": val_loss_sum / max(1, val_n),
        "Pd": float(Pd),
        "Fa": float(Fa),
        "Fa_1e6": float(Fa * 1e6),
    }


def parse_args():
    ap = argparse.ArgumentParser('CFGNet training')

    ap.add_argument("--root", type=str, default='datasets/SIRST-UAVB')
    ap.add_argument("--train_list", type=str, default='datasets/SIRST-UAVB/img_idx/trainval.txt')
    ap.add_argument("--val_list", type=str, default='datasets/SIRST-UAVB/img_idx/test.txt')
    ap.add_argument("--train_img_dir", type=str, default="images")
    ap.add_argument("--train_mask_dir", type=str, default="masks")
    ap.add_argument("--val_img_dir", type=str, default="images")
    ap.add_argument("--val_mask_dir", type=str, default="masks")

    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pretrain_path", type=str, default='checkpoints/InfMAE_Inf30.pth')
    ap.add_argument("--amp", default=False,action="store_true")
    ap.add_argument("--save_dir", type=str, default='outputs/CFGNet')
    ap.add_argument("--resume", type=str, default='')


    ap.add_argument("--eval", default=False, action="store_true")


    ap.add_argument("--log_jsonl", type=str, default=None)
    ap.add_argument("--log_txt", type=str, default=None)

    return ap.parse_args()


def setup_seed(seed):
    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = parse_args()
    aux_weights = resolve_aux_weights(args.root, args.train_list, args.val_list)
    print(f"RSS auxiliary weights [s4, s8, s16]: {aux_weights}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_seed(42)
    ensure_dir(args.save_dir)
    log_jsonl_path = args.log_jsonl or os.path.join(args.save_dir, "log.jsonl")
    log_txt_path = args.log_txt or os.path.join(args.save_dir, "train.log")

    loader = dataset_nuaa_sirst.build_loader if 'NUAA' in args.train_list else build_loader
    train_loader, val_loader = loader(
        root=args.root, train_list=args.train_list, val_list=args.val_list,
        train_img_dir=args.train_img_dir, train_mask_dir=args.train_mask_dir,
        val_img_dir=args.val_img_dir, val_mask_dir=args.val_mask_dir,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )

    model = create_model(
        pretrain_path=args.pretrain_path,
        aux_weights=aux_weights,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)


    use_amp = bool(args.amp)
    autocast_dtype = torch.float32
    use_grad_scaler = False
    if use_amp and device.type == 'cuda':
        bf16_supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        if bf16_supported:
            autocast_dtype = torch.bfloat16
            use_grad_scaler = False
        else:
            autocast_dtype = torch.float16
            use_grad_scaler = True
    else:
        autocast_dtype = torch.float32
        use_grad_scaler = False

    scaler = GradScaler(enabled=use_grad_scaler)

    vis_train_dir = os.path.join(args.save_dir, "vis_train")
    vis_val_dir = os.path.join(args.save_dir, "vis_val")
    ensure_dir(vis_train_dir)
    ensure_dir(vis_val_dir)

    best_niou = -1.0
    start_epoch = 0

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = load_ckpt(ckpt["model"], model)

        start_epoch = ckpt.get("epoch", 0) + 1
        best_niou = ckpt.get("best_niou", best_niou)
        print(f"=> Resumed from {args.resume} at epoch {start_epoch}, best_nIoU={best_niou:.4f}")

    if args.eval:
        print("Running evaluation only...")
        sample_shape = tuple(next(iter(val_loader))["image"].shape[1:])
        measure_efficiency(model, input_shape=(1, *sample_shape), device=device)
        metrics = evaluate(
            model, val_loader, device, use_amp=args.amp
        )
        line = (f"val_loss={metrics['val_loss']:.4f}  "
            f"IoU={metrics['IoU']:.4f}  "
            f"nIoU={metrics['nIoU']:.4f}  "
            f"P={metrics['P']}  "
            f"R={metrics['R']}  "
            f"F1={metrics['F1']}  "
            f"Pd={metrics['Pd']:.4f}  "
            f"Fa={metrics['Fa']*1e6:.4f}")

        print(line)
        return

    for epoch in range(start_epoch, args.epochs):
        model.train()
        pbar = tqdm(train_loader, ncols=150, desc=f"Epoch {epoch+1}/{args.epochs}")

        epoch_loss_sum = 0.0
        epoch_aux_sums = {}

        for it, batch in enumerate(pbar):
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                out = model(imgs)
                loss_dict = model.compute_loss(out, masks)
                loss = loss_dict["loss"]

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            lr_now = optimizer.param_groups[0]['lr']
            epoch_loss_sum += float(loss.item())

            for k, v in loss_dict.items():
                if k == 'loss':
                    continue
                try:
                    val = float(v.item()) if hasattr(v, 'item') else float(v)
                except Exception:
                    continue
                epoch_aux_sums[k] = epoch_aux_sums.get(k, 0.0) + val

            postfix = {'loss': f"{float(loss.item()):.4f}", 'lr': f"{lr_now:.2e}"}
            for k, v in loss_dict.items():
                if k == 'loss':
                    continue
                try:
                    val = float(v.item()) if hasattr(v, 'item') else float(v)
                except Exception:
                    continue

                postfix[k] = f"{val:.4f}"

            pbar.set_postfix(postfix)

            if it == 0 and epoch == start_epoch:

                save_vis_triplet(imgs, masks, out, vis_train_dir,
                                 img_paths=batch.get('img_path', None))

        loss_tr = epoch_loss_sum / max(1, len(train_loader))
        aux_avg = {k: v / max(1, len(train_loader)) for k, v in epoch_aux_sums.items()}

        metrics = evaluate(
            model, val_loader, device,
            use_amp=use_amp,
        )

        aux_str = ', '.join([f"{k}={v:.4f}" for k, v in aux_avg.items()]) if aux_avg else ''

        line = (f"[epoch {epoch+1}] "
            f"train_loss={loss_tr:.4f} {('('+aux_str+')') if aux_str else ''}  "
            f"val_loss={metrics['val_loss']:.4f}  "
            f"IoU={metrics['IoU']:.4f}  "
            f"P={metrics['P']}  "
            f"R={metrics['R']}  "
            f"F1={metrics['F1']}  "
            f"nIoU={metrics['nIoU']:.4f}  "
            f"Pd={metrics['Pd']:.4f}  "
            f"Fa={metrics['Fa_1e6']:.4f}")
        print(line)
        append_txt(log_txt_path, line)

        is_best = metrics["nIoU"] > best_niou
        if is_best:
            best_niou = metrics["nIoU"]

            try:
                val_iter = iter(val_loader)
                val_batch = next(val_iter)
            except Exception:
                val_batch = None
            if val_batch is not None:
                imgs_v = val_batch["image"].to(device, non_blocking=True)
                masks_v = val_batch["mask"].to(device, non_blocking=True)
                img_paths_v = val_batch.get("img_path", None)
                model.eval()
                with torch.no_grad():
                    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                        out_v = model(imgs_v)

                    save_vis_triplet(imgs_v, masks_v, out_v, vis_val_dir,
                             img_paths=img_paths_v)

        json_obj = {
            "epoch": epoch + 1,
            "train_loss": float(loss_tr),
            "val_loss": float(metrics["val_loss"]),
            "IoU": float(metrics["IoU"]),
            "F1": float(metrics["F1"]),
            "nIoU": float(metrics["nIoU"]),
            "best_nIoU": float(best_niou),
            "Pd": float(metrics["Pd"]),
            "Fa_1e6": float(metrics["Fa_1e6"]),
            "is_best": bool(is_best),
        }

        append_jsonl(log_jsonl_path, json_obj)

        ckpt = model.state_dict()

        if is_best:
            if epoch > 50:
                save_ckpt({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_niou": float(best_niou),
            }, os.path.join(args.save_dir, f"best_{float(best_niou):.4f}_E{epoch+1}.pth"))
            else:
                save_ckpt({
                    "epoch": epoch,
                    "model": ckpt,
                    "optimizer": optimizer.state_dict(),
                    "best_niou": float(best_niou),
                }, os.path.join(args.save_dir, f"best.pth"))

    print(f"Training done. Best nIoU={best_niou:.4f}. Checkpoints in {args.save_dir}")
    print(f"Logs: {log_jsonl_path} | {log_txt_path}")


if __name__ == "__main__":
    main()
