#!/usr/bin/env python3
import os
import argparse
import numpy as np
from PIL import Image


def min_pool_2x2(img: np.ndarray) -> np.ndarray:
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale, got {img.shape}")
    h, w = img.shape
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"Expected even H,W for 2x2 pooling, got {img.shape}")
    return img.reshape(h // 2, 2, w // 2, 2).min(axis=(1, 3))


def load_map_png(png_path: str):
    raw = np.array(Image.open(png_path).convert("L"), dtype=np.uint8)
    pooled = min_pool_2x2(raw)

    # robot start cell from pooled image (value == 208)
    robot_cells = np.argwhere(pooled == 208)  # (y,x)
    robot_cell = None
    if len(robot_cells) > 0:
        # follow env logic: pick an arbitrary one (index 10 if exists)
        idx = 10 if len(robot_cells) > 10 else 0
        y, x = robot_cells[idx]
        robot_cell = (int(x), int(y))  # (x,y)

    # free mask rule
    free_mask = (pooled > 150) | ((pooled <= 80) & (pooled >= 50))

    # ground_truth map in env: 255=free, 1=obstacle
    ground_truth = free_mask.astype(np.uint8) * 254 + 1

    # occupancy map: 0=free, 1=obstacle (compatible with dataset_worker)
    occ = (ground_truth == 1).astype(np.uint8)

    return raw, pooled, ground_truth, occ, robot_cell


def main():
    parser = argparse.ArgumentParser()
    # parser.add_argument("png", type=str, help="path to map png, e.g. maps_test/1.png")
    parser.add_argument("--out-dir", type=str, default=None, help="optional output dir")
    args = parser.parse_args()

    raw, pooled, gt, occ, robot_cell = load_map_png(
        "/home/furina/code_learnning/DARE/maps_train/1.png"
    )

    h, w = pooled.shape
    free_ratio = float((occ == 0).sum()) / float(occ.size)

    print(f"raw size: {raw.shape}")
    print(f"pooled size: {pooled.shape} (used by env)")
    print(f"robot_cell (x,y): {robot_cell}")
    print(f"free_ratio: {free_ratio:.3f}")
    print(
        f"unique pooled values: {np.unique(pooled)[:20]}{'...' if np.unique(pooled).size > 20 else ''}"
    )

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        # save occupancy as .npy
        np.save(os.path.join(args.out_dir, "occ.npy"), occ)
        # save ground_truth as png for inspection
        Image.fromarray(gt).save(os.path.join(args.out_dir, "ground_truth.png"))
        # save pooled grayscale for inspection
        Image.fromarray(pooled).save(os.path.join(args.out_dir, "pooled.png"))
        print(f"saved: {args.out_dir}/occ.npy, ground_truth.png, pooled.png")


if __name__ == "__main__":
    main()
