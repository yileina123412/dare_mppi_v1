#!/usr/bin/env python3
import argparse
import gzip
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from dynamic_gen_2 import DynamicWorld, OccupancyRenderer


def load_dataset(path):
    with open(path, "rb") as f:
        magic = f.read(4)

    # LZ4 frame magic: 04 22 4D 18, GZIP: 1F 8B
    if magic.startswith(b"\x04\x22\x4d\x18"):
        import importlib

        lz4_frame = importlib.import_module("lz4.frame")
        with lz4_frame.open(path, "rb") as f:
            return pickle.loads(f.read())

    if magic.startswith(b"\x1f\x8b"):
        with gzip.open(path, "rb") as f:
            return pickle.load(f)

    # fallback: try lz4 then gzip
    try:
        import importlib

        lz4_frame = importlib.import_module("lz4.frame")
        with lz4_frame.open(path, "rb") as f:
            return pickle.loads(f.read())
    except Exception:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)


def load_base_map(base_map_path, embedded_map):
    if embedded_map is not None:
        return embedded_map
    from PIL import Image

    return np.array(Image.open(base_map_path).convert("L"), dtype=np.uint8)


def render_frame(base_map, frame, goal_cell=None, goal_value=209):
    img = base_map.copy()
    # 终点
    if goal_cell is not None:
        gx, gy = goal_cell
        if 0 <= gx < img.shape[1] and 0 <= gy < img.shape[0]:
            img[gy, gx] = goal_value
    # 动态障碍：仅用于可视化覆盖
    pos = frame["obstacles_pos"]
    r = frame["obstacles_r"]
    yy, xx = np.indices(img.shape)
    for i in range(len(pos)):
        cx, cy = pos[i]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r[i] ** 2
        img[mask] = 127
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pkl", type=str, help="path to .pkl.lz4 or .pkl.gz")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    data = load_dataset(args.pkl)
    header = data["header"]
    frames = data.get("frames", [])
    base_map = load_base_map(header["base_map_path"], header.get("base_map", None))
    goal_cell = header.get("goal_cell", None)
    goal_value = header.get("goal_value", 209)
    sim_init = header.get("sim_init", None)
    start_cells = np.argwhere(base_map == 208)
    start_cell = None
    if len(start_cells) > 0:
        sy, sx = start_cells[0]
        start_cell = (int(sx), int(sy))

    # 兼容旧文件：尝试从底图中恢复终点
    if goal_cell is None:
        ys, xs = np.nonzero(base_map == goal_value)
        if len(xs) > 0:
            goal_cell = (int(xs[0]), int(ys[0]))

    if args.no_gui:
        # 保存第一帧静态图
        img = render_frame(base_map, frames[0], goal_cell, goal_value)
        plt.imshow(img, cmap="gray", vmin=0, vmax=255)
        plt.title("Frame 0")
        plt.show()
        return

    fig, ax = plt.subplots()
    if sim_init is not None:
        world = DynamicWorld(base_map=base_map, dt=sim_init.get("dt", 0.1))
        world.set_obstacles(
            sim_init["obstacles_pos"],
            sim_init["obstacles_vel"],
            sim_init["obstacles_r"],
        )
        if "obstacles_path_a" in sim_init and "obstacles_path_b" in sim_init:
            world.set_routes(sim_init["obstacles_path_a"], sim_init["obstacles_path_b"])
        world.set_goal_cell(sim_init.get("goal_cell", goal_cell))
        renderer = OccupancyRenderer(world)
        img0, _, _ = renderer.render()
    else:
        img0 = render_frame(base_map, frames[0], goal_cell, goal_value)
    im = ax.imshow(img0, cmap="gray", vmin=0, vmax=255)
    ax.set_title("Dynamic Map Playback")

    # 叠加明显标记
    start_artist = None
    goal_artist = None
    if start_cell is not None:
        sx, sy = start_cell
        start_artist = ax.scatter(
            [sx],
            [sy],
            c="#00FFFF",
            s=140,
            marker="o",
            edgecolors="black",
            linewidths=1.0,
            label="start",
            zorder=3,
        )
    if goal_cell is not None:
        gx, gy = goal_cell
        goal_artist = ax.scatter(
            [gx],
            [gy],
            c="#00FF66",
            s=180,
            marker="X",
            edgecolors="black",
            linewidths=1.0,
            label="goal",
            zorder=3,
        )
    if start_artist is not None or goal_artist is not None:
        ax.legend(loc="upper right")

    def update(i):
        if sim_init is not None:
            world.step()
            img, _, _ = renderer.render()
        else:
            img = render_frame(base_map, frames[i], goal_cell, goal_value)
        im.set_data(img)
        artists = [im]
        if start_artist is not None:
            artists.append(start_artist)
        if goal_artist is not None:
            artists.append(goal_artist)
        return artists

    _ = FuncAnimation(
        fig, update, frames=len(frames), interval=50, blit=True, repeat=False
    )
    plt.show()


if __name__ == "__main__":
    main()
