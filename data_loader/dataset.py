import os
import cv2
import random
from typing import List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


def _ensure_rgb(img: np.ndarray) -> np.ndarray:
    """Repeat a single infrared channel to three channels; retain existing RGB images."""
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    return img


def _normalize(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_DEFAULT_MEAN) / IMAGENET_DEFAULT_STD
    return img


def _random_flip(img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    img:  H x W x C
    mask: H x W
    """

    if random.random() < 0.5:
        img = np.flip(img, axis=1)
        mask = np.flip(mask, axis=1)

    if random.random() < 0.5:
        img = np.flip(img, axis=0)
        mask = np.flip(mask, axis=0)

    img = np.ascontiguousarray(img)
    mask = np.ascontiguousarray(mask)
    return img, mask


class IRSAMStyleSegDataset(Dataset):
    IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

    def __init__(
        self,
        root: str,
        list_file: str,
        img_dir: str,
        mask_dir: str,
        training: bool=True,
    ):
        super().__init__()
        self.root = root
        self.list_file = list_file
        self.training = training

        self.img_dir = img_dir if os.path.isabs(img_dir) else os.path.join(root, img_dir)
        self.mask_dir = mask_dir if os.path.isabs(mask_dir) else os.path.join(root, mask_dir)
        self.samples = self._load_from_list(list_file)

        assert len(self.samples) > 0, "No samples found."

    def _resolve_file(self, token: str, base_dir: str, exts: Tuple[str, ...]) -> str:
        """Resolve an absolute path, a path relative to root/base_dir, or a filename with an optional extension."""
        token = token.strip()

        if os.path.isabs(token) and os.path.exists(token):
            return token

        p = os.path.join(self.root, token)
        if os.path.exists(p):
            return p

        p = os.path.join(base_dir, token)
        if os.path.exists(p):
            return p

        stem, ext = os.path.splitext(token)
        if ext == "":
            for e in exts:
                p = os.path.join(base_dir, stem + e)
                if os.path.exists(p):
                    return p

            for e in exts:
                p = os.path.join(self.root, stem + e)
                if os.path.exists(p):
                    return p

        raise FileNotFoundError(f"Cannot resolve path from token='{token}', base_dir='{base_dir}'")

    def _load_from_list(self, list_fp: str) -> List[Tuple[str, str]]:
        out = []
        with open(list_fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()

                if len(parts) == 1:
                    img_tok = parts[0]
                    mask_tok = parts[0]
                else:
                    img_tok, mask_tok = parts[0], parts[1]

                img_path = self._resolve_file(img_tok, self.img_dir, self.IMG_EXTS)

                mask_path = self._resolve_file(mask_tok, self.mask_dir, self.IMG_EXTS)

                out.append((img_path, mask_path))
        return out

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(img_path)
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = _ensure_rgb(img)

        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        mask = mask.astype(np.uint8)

        if mask.max() <= 1:
            mask = (mask > 0).astype(np.uint8)
        else:

            mask = (mask >= 128).astype(np.uint8)

        if self.training:
            img, mask = _random_flip(img, mask)

        img = _normalize(img)
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()

        mask = torch.from_numpy(mask.astype(np.int64))
        sample = {
            "image": img,
            "mask": mask,
            "img_path": img_path,
            "mask_path": mask_path,
        }
        return sample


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
    train_set = IRSAMStyleSegDataset(
        root=root, list_file=train_list, img_dir=train_img_dir, mask_dir=train_mask_dir,
         training=True,
    )
    val_set = IRSAMStyleSegDataset(
        root=root, list_file=val_list, img_dir=val_img_dir, mask_dir=val_mask_dir,
         training=False,
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True, drop_last=False)
    return train_loader, val_loader
