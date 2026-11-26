import os
import cv2
import random
from typing import List, Tuple, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


def ensure_rgb(img: np.ndarray) -> np.ndarray:
    """Repeat a single channel to three channels; otherwise retain the RGB uint8 image."""
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    return img


def normalize_img(img_rgb_uint8: np.ndarray) -> np.ndarray:
    """HWC RGB uint8 -> HWC float32 normalized"""
    x = img_rgb_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_DEFAULT_MEAN) / IMAGENET_DEFAULT_STD
    return x


def random_flip(img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply horizontal and vertical flips without changing image scale."""
    if random.random() < 0.5:
        img = np.flip(img, axis=1)
        mask = np.flip(mask, axis=1)
    if random.random() < 0.5:
        img = np.flip(img, axis=0)
        mask = np.flip(mask, axis=0)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


def center_pad_to_zero(img: np.ndarray, mask: np.ndarray, th: int, tw: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Center-pad the image (HWC) and mask (HW) with zeros to at least (th, tw).
    Return the padded pair and padding (top, bottom, left, right)."""
    h, w = img.shape[:2]
    pad_top = max((th - h) // 2, 0)
    pad_bottom = max(th - h - pad_top, 0)
    pad_left = max((tw - w) // 2, 0)
    pad_right = max(tw - w - pad_left, 0)

    if pad_top == pad_bottom == pad_left == pad_right == 0:
        return img, mask, (0, 0, 0, 0)

    img_pad = cv2.copyMakeBorder(
        img, pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    mask_pad = cv2.copyMakeBorder(
        mask, pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT, value=0
    )
    return img_pad, mask_pad, (pad_top, pad_bottom, pad_left, pad_right)


def crop(img: np.ndarray, mask: np.ndarray, y0: int, x0: int, th: int, tw: int) -> Tuple[np.ndarray, np.ndarray]:
    return img[y0:y0 + th, x0:x0 + tw], mask[y0:y0 + th, x0:x0 + tw]


def random_crop(img: np.ndarray, mask: np.ndarray, th: int, tw: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Randomly crop a training image/mask pair to (th, tw)."""
    h, w = img.shape[:2]
    assert h >= th and w >= tw, f"random crop needs h>=th & w>=tw, got {(h, w)} vs {(th, tw)}"
    y0 = random.randint(0, h - th) if h > th else 0
    x0 = random.randint(0, w - tw) if w > tw else 0
    out_img, out_mask = crop(img, mask, y0, x0, th, tw)
    return out_img, out_mask, (y0, x0, th, tw)


def bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return the foreground bounding box (y1, y2, x1, x2), with exclusive upper bounds, or None for an empty mask."""
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    return (y1, y2, x1, x2)


def deterministic_crop_by_gt(img: np.ndarray, mask: np.ndarray, th: int, tw: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Deterministically crop around the foreground bounding box during validation.
    Constrain the window to cover the box when it fits; center-crop an empty mask."""
    h, w = img.shape[:2]
    assert h >= th and w >= tw, f"val crop needs h>=th & w>=tw, got {(h, w)} vs {(th, tw)}"

    bb = bbox_from_mask(mask)
    if bb is None:
        y0 = (h - th) // 2
        x0 = (w - tw) // 2
        out_img, out_mask = crop(img, mask, y0, x0, th, tw)
        return out_img, out_mask, (y0, x0, th, tw)

    y1, y2, x1, x2 = bb
    cy = (y1 + y2) // 2
    cx = (x1 + x2) // 2

    y0_min, y0_max = 0, h - th
    x0_min, x0_max = 0, w - tw

    y0_low = max(y0_min, y2 - th)
    y0_high = min(y0_max, y1)

    x0_low = max(x0_min, x2 - tw)
    x0_high = min(x0_max, x1)

    if y0_low > y0_high:
        y0 = int(np.clip(cy - th // 2, y0_min, y0_max))
    else:
        y0 = int(np.clip(cy - th // 2, y0_low, y0_high))

    if x0_low > x0_high:
        x0 = int(np.clip(cx - tw // 2, x0_min, x0_max))
    else:
        x0 = int(np.clip(cx - tw // 2, x0_low, x0_high))

    out_img, out_mask = crop(img, mask, y0, x0, th, tw)
    return out_img, out_mask, (y0, x0, th, tw)


class NUAA_SIRST_Seg(Dataset):
    IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    def __init__(self, root: str, list_file: str, img_dir: str, mask_dir: str, training: bool):
        super().__init__()
        self.root = root
        self.list_file = list_file
        self.img_dir = img_dir if os.path.isabs(img_dir) else os.path.join(root, img_dir)
        self.mask_dir = mask_dir if os.path.isabs(mask_dir) else os.path.join(root, mask_dir)
        self.training = training
        self.crop_size = 256

        self.samples = self._load_pairs(self.list_file)

    def _resolve_with_ext(self, base_dir: str, token: str, exts: Tuple[str, ...]) -> str:
        token = token.strip().replace("\\", "/")
        if os.path.isabs(token) and os.path.exists(token):
            return token

        cand = os.path.join(self.root, token)
        if os.path.exists(cand):
            return cand

        cand = os.path.join(base_dir, token)
        if os.path.exists(cand):
            return cand

        stem, ext = os.path.splitext(token)
        if ext == "":
            for e in exts:
                cand = os.path.join(base_dir, stem + e)
                if os.path.exists(cand):
                    return cand
            for e in exts:
                cand = os.path.join(self.root, stem + e)
                if os.path.exists(cand):
                    return cand

        raise FileNotFoundError(f"Cannot resolve: token={token}, base_dir={base_dir}")

    def _load_pairs(self, list_fp: str) -> List[Tuple[str, str]]:
        pairs = []
        with open(list_fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                img_tok = parts[0]
                mask_tok = parts[0] if len(parts) == 1 else parts[1]

                img_path = self._resolve_with_ext(self.img_dir, img_tok, self.IMG_EXTS)
                mask_path = self._resolve_with_ext(self.mask_dir, mask_tok, self.IMG_EXTS)
                pairs.append((img_path, mask_path))

        if len(pairs) == 0:
            raise RuntimeError(f"No samples in list file: {list_fp}")
        return pairs

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        img_raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img_raw is None:
            raise FileNotFoundError(img_path)

        if img_raw.ndim == 3 and img_raw.shape[2] == 4:
            img_raw = cv2.cvtColor(img_raw, cv2.COLOR_BGRA2BGR)
        if img_raw.ndim == 3:
            img_raw = cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB)
        img_raw = ensure_rgb(img_raw)

        mask_raw = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask_raw is None:
            raise FileNotFoundError(mask_path)
        if mask_raw.ndim == 3:
            if mask_raw.shape[2] == 4:
                mask_raw = cv2.cvtColor(mask_raw, cv2.COLOR_BGRA2GRAY)
            else:
                mask_raw = cv2.cvtColor(mask_raw, cv2.COLOR_BGR2GRAY)


        ih, iw = img_raw.shape[:2]
        mh, mw = mask_raw.shape[:2]
        if (ih != mh) or (iw != mw):
            mask = cv2.resize(mask_raw, (iw, ih), interpolation=cv2.INTER_NEAREST)
        else:
            mask = mask_raw

        img = img_raw

        mask = mask.astype(np.uint8)

        if mask.max() <= 1:
            mask = (mask > 0).astype(np.uint8)
        else:

            mask = (mask >= 128).astype(np.uint8)

        if self.training:
            img, mask = random_flip(img, mask)

        th = tw = self.crop_size
        img, mask, pad = center_pad_to_zero(img, mask, th, tw)

        if img.shape[0] > th or img.shape[1] > tw:
            if self.training:
                img, mask, crop_box = random_crop(img, mask, th, tw)
            else:
                img, mask, crop_box = deterministic_crop_by_gt(img, mask, th, tw)
        else:
            crop_box = (0, 0, th, tw)


        img_norm = normalize_img(img)
        img_t = torch.from_numpy(img_norm.transpose(2, 0, 1)).float()
        mask_t = torch.from_numpy(mask.astype(np.int64))

        out = {
            "image": img_t,
            "mask": mask_t,
            "img_path": img_path,
            "mask_path": mask_path,
            "pad": pad,
            "crop_box": crop_box
        }

        return out


def build_loader(
    root: str,
    train_list: str,
    val_list: str,
    train_img_dir: str,
    train_mask_dir: str,
    val_img_dir: str,
    val_mask_dir: str,
    batch_size: int=8,
    num_workers: int=4,
):
    train_set = NUAA_SIRST_Seg(
        root=root,
        list_file=train_list,
        img_dir=train_img_dir,
        mask_dir=train_mask_dir,
        training=True,
    )
    val_set = NUAA_SIRST_Seg(
        root=root,
        list_file=val_list,
        img_dir=val_img_dir,
        mask_dir=val_mask_dir,
        training=False,
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False
    )
    return train_loader, val_loader
