"""Convert local-map dataset zarr to ExplorationMapDataset format.

This repo's dataset generation (see dataset_driver.py) stores map data as:
  data/local_map: (N, 1, H, W) float32 or uint8/float
  data/state: (N, 2) float32 (x, y) in cell coordinates
  data/action: (N, HORIZON, 2) float32 relative future trajectory
  meta/episode_ends: (E,) int{32,64} cumulative episode end indices

However, diffusion_policy.dataset.exploration_map_dataset.ExplorationMapDataset
expects keys:
  data/img: (N, H, W) or (N, 1, H, W) image-like grayscale (0-255)
  data/state: (N, 2)
  data/action: (N, 2) single-step action per time step
  meta/episode_ends: (E,) cumulative episode ends

We convert:
  img := local_map[0] scaled to uint8 0-255 (default: obstacle=255, free=0)
  action := first step of trajectory (default) -> action[:, 0, :]

Example:
  /home/furina/anaconda3/envs/env_dare/bin/python convert_zarr_to_exploration_map.py \
    --in dataset/ground_truth_map_H32_L64_train_10/data.zarr \
    --out dataset/ground_truth_map_H32_L64_train_10/data_exploration_map.zarr \
    --action-mode first
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import zarr


def _as_uint8_image(local_map: np.ndarray, invert: bool) -> np.ndarray:
    """Convert occupancy-like local_map to uint8 grayscale.

    Accepts (N, 1, H, W) or (N, H, W). Returns (N, H, W) uint8.
    """

    if local_map.ndim == 4:
        # (N,1,H,W) -> (N,H,W)
        if local_map.shape[1] != 1:
            raise ValueError(f"Expected channel dim=1, got {local_map.shape}")
        lm = local_map[:, 0]
    elif local_map.ndim == 3:
        lm = local_map
    else:
        raise ValueError(f"Expected local_map of ndim 3 or 4, got {local_map.shape}")

    # robust scaling: if already uint8-like, keep; else map 0/1 -> 0/255
    if lm.dtype == np.uint8:
        img = lm
    else:
        lm_f = lm.astype(np.float32)
        # If values are 0/1 (or close), scale to 0..255.
        if lm_f.max() <= 1.0 + 1e-6:
            img = np.clip(lm_f * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            # If already 0..255-ish, clip.
            img = np.clip(lm_f, 0.0, 255.0).astype(np.uint8)

    if invert:
        img = (255 - img).astype(np.uint8)

    return img


def _single_step_action(action: np.ndarray, mode: str) -> np.ndarray:
    """Convert (N, T, 2) to (N, 2)."""

    if action.ndim != 3 or action.shape[-1] != 2:
        raise ValueError(f"Expected action shape (N,T,2), got {action.shape}")

    if action.shape[1] < 1:
        raise ValueError(f"Action horizon is empty: {action.shape}")

    if mode == "first":
        a = action[:, 0, :]
    elif mode == "last":
        a = action[:, -1, :]
    elif mode == "mean":
        a = action.mean(axis=1)
    else:
        raise ValueError(f"Unknown action-mode: {mode}")

    return a.astype(np.float32)


def convert_zarr(
    in_path: str,
    out_path: str,
    action_mode: str = "first",
    invert_image: bool = False,
    chunk_size: int = 8192,
) -> None:
    in_path = os.path.expanduser(in_path)
    out_path = os.path.expanduser(out_path)

    zin = zarr.open(in_path, mode="r")
    if "data" not in zin or "meta" not in zin:
        raise ValueError(f"Input zarr missing groups 'data'/'meta': {in_path}")

    data_in = zin["data"]
    meta_in = zin["meta"]

    if "local_map" not in data_in:
        raise KeyError("Input missing data/local_map")
    if "local_goal" not in data_in:
        raise KeyError("Input missing data/local_goal")
    if "action" not in data_in:
        raise KeyError("Input missing data/action")
    if "episode_ends" not in meta_in:
        raise KeyError("Input missing meta/episode_ends")

    local_map_arr = data_in["local_map"]
    state_arr = data_in["local_goal"]
    action_arr = data_in["action"]
    episode_ends = meta_in["episode_ends"][:]

    n = int(local_map_arr.shape[0])
    if n == 0:
        raise ValueError("Input dataset is empty (N=0)")

    if int(state_arr.shape[0]) != n or int(action_arr.shape[0]) != n:
        raise ValueError(
            f"Time dimension mismatch: local_map {local_map_arr.shape[0]}, "
            f"state {state_arr.shape[0]}, action {action_arr.shape[0]}"
        )

    # Create output
    zout = zarr.open(out_path, mode="w")
    data_out = zout.create_group("data")
    meta_out = zout.create_group("meta")

    # Infer H,W
    if local_map_arr.ndim == 4:
        _, c, h, w = local_map_arr.shape
        if c != 1:
            raise ValueError(f"Expected local_map channels=1, got {local_map_arr.shape}")
    elif local_map_arr.ndim == 3:
        _, h, w = local_map_arr.shape
    else:
        raise ValueError(f"Unexpected local_map shape: {local_map_arr.shape}")

    # Create datasets with fixed shapes; write in chunks to avoid huge RAM.
    img_out = data_out.create_dataset(
        "img",
        shape=(n, h, w),
        chunks=(min(chunk_size, n), h, w),
        dtype=np.uint8,
    )
    state_out = data_out.create_dataset(
        "state",
        shape=(n, 2),
        chunks=(min(chunk_size, n), 2),
        dtype=np.float32,
    )
    action_out = data_out.create_dataset(
        "action",
        shape=(n, 2),
        chunks=(min(chunk_size, n), 2),
        dtype=np.float32,
    )

    meta_out.create_dataset(
        "episode_ends",
        data=episode_ends.astype(np.int64),
        chunks=True,
    )

    # Chunked copy/convert
    step = int(max(1, chunk_size))
    for start in range(0, n, step):
        end = min(n, start + step)

        local_map = local_map_arr[start:end]
        img = _as_uint8_image(local_map, invert=invert_image)

        state = state_arr[start:end].astype(np.float32)
        action = action_arr[start:end]
        action_step = _single_step_action(action, mode=action_mode)

        img_out[start:end] = img
        state_out[start:end] = state
        action_out[start:end] = action_step

    # Basic sanity: last episode_end should equal N
    if len(episode_ends) > 0 and int(episode_ends[-1]) != n:
        raise ValueError(
            f"meta/episode_ends[-1]={episode_ends[-1]} does not match N={n}. "
            "Input dataset might be inconsistent."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True, help="Input zarr path")
    parser.add_argument("--out", dest="out_path", required=True, help="Output zarr path")
    parser.add_argument(
        "--action-mode",
        default="first",
        choices=["first", "last", "mean"],
        help="How to reduce (N,T,2) trajectory to (N,2) single-step action",
    )
    parser.add_argument(
        "--invert-image",
        action="store_true",
        help="Invert grayscale (img := 255 - img). Useful if you want free=255, obstacle=0.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=8192,
        help="Chunk size along time dimension when converting",
    )
    args = parser.parse_args()

    convert_zarr(
        in_path=args.in_path,
        out_path=args.out_path,
        action_mode=args.action_mode,
        invert_image=bool(args.invert_image),
        chunk_size=int(args.chunk_size),
    )


if __name__ == "__main__":
    main()
