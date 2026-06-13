r"""
(left image, metric depth label) dataset over osl12 SGBM labels (Stage 9 Phase A).

Labels come from src.distill.labels_sgbm (uint16 mm PNGs + per-seq index.json).
Splits come from dataset_manifest.json (train = seq_0000-0008, val = 0009-0011;
val includes the fully held-out recording day 19-02-2024 -- NEVER train on val).

Images are resized to 518x392 (multiples of 14 for the DAv2 ViT patch grid),
normalized with ImageNet stats. Depth labels resized with NEAREST (no
interpolation across the invalid-pixel mask). valid = label > 0 within
[DEPTH_MIN, DEPTH_MAX].
"""

import os, json
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

DATASET = r"E:/UW-SIM-OUTPUT/holoocean/osl12"
LABELS = os.path.join(DATASET, "_depth_sgbm")
IN_W, IN_H = 518, 392                 # multiples of 14 (ViT-S/14), ~4:3
DEPTH_MIN_M, DEPTH_MAX_M = 0.3, 20.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_split(split):
    man = json.load(open(os.path.join(DATASET, "dataset_manifest.json")))
    return [s["name"] for s in man["sequences"]
            if s["status"] == "ok" and s["split"] == split]


class OslDepthDataset(Dataset):
    def __init__(self, split="train", augment=None, limit_seqs=None):
        self.augment = augment if augment is not None else (split == "train")
        self.items = []                       # (img_path, label_path)
        seqs = list_split(split)
        if limit_seqs:
            seqs = seqs[:limit_seqs] if isinstance(limit_seqs, int) else limit_seqs
        for seq in seqs:
            idx_path = os.path.join(LABELS, seq, "index.json")
            if not os.path.exists(idx_path):
                continue
            idx = json.load(open(idx_path))
            for fr in idx["frames"]:
                self.items.append((
                    os.path.join(DATASET, seq, "cam_left", fr["file"]),
                    os.path.join(LABELS, seq, fr["file"]),
                ))
        if not self.items:
            raise RuntimeError(f"no labelled frames found for split={split} "
                               f"(did labels_sgbm run?)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_path, lab_path = self.items[i]
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        lab = cv2.imread(lab_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0

        img = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        lab = cv2.resize(lab, (IN_W, IN_H), interpolation=cv2.INTER_NEAREST)

        if self.augment and np.random.rand() < 0.5:    # horizontal flip
            img = img[:, ::-1].copy()
            lab = lab[:, ::-1].copy()

        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        valid = (lab > DEPTH_MIN_M) & (lab < DEPTH_MAX_M)

        return {
            "image": torch.from_numpy(img.transpose(2, 0, 1)),
            "depth": torch.from_numpy(lab),
            "valid": torch.from_numpy(valid),
            "path": img_path,
        }
