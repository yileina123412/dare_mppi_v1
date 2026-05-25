#!/usr/bin/env python3
import argparse
import os
import pickle
import gzip
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, Circle


def load_compressed(path: str) -> dict:
    if path.endswith(".lz4"):
        import importlib

        lz4_frame = importlib.import_module("lz4.frame")
        with lz4_frame.open(path, mode="rb") as f:
            return pickle.loads(f.read())
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def load_base_map(png_path: str) -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(png_path).convert("L"), dtype=np.uint8)


def get_ego_window(
    base_map: np.ndarray, cx: float, cy: float, window_size: int, pad_value: int = 0
) -> np.ndarray:
    """
    核心裁剪函数：以 (cx, cy) 为中心，抠出 window_size x window_size 的局部图。
    超出边界的部分用 pad_value (墙壁) 填充。
    """
    h, w = base_map.shape
    cx_int, cy_int = int(round(cx)), int(round(cy))
    half = window_size // 2

    # 计算在原图上的裁剪边界
    y_min, y_max = cy_int - half, cy_int + half + (window_size % 2)
    x_min, x_max = cx_int - half, cx_int + half + (window_size % 2)

    # 计算需要 Padding 的大小（如果越界的话）
    pad_top = max(0, -y_min)
    pad_bottom = max(0, y_max - h)
    pad_left = max(0, -x_min)
    pad_right = max(0, x_max - w)

    # 修正原图的合法读取边界
    valid_y_min, valid_y_max = max(0, y_min), min(h, y_max)
    valid_x_min, valid_x_max = max(0, x_min), min(w, x_max)

    # 提取合法区域
    if valid_y_min >= valid_y_max or valid_x_min >= valid_x_max:
        # 极端情况：整个框都在地图外面
        return np.full((window_size, window_size), pad_value, dtype=base_map.dtype)

    valid_crop = base_map[valid_y_min:valid_y_max, valid_x_min:valid_x_max]

    # 使用 numpy.pad 填充越界部分
    local_window = np.pad(
        valid_crop,
        ((pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
        constant_values=pad_value,
    )

    return local_window


def main():
    parser = argparse.ArgumentParser(description="局部窗口视野大小测试")
    parser.add_argument("map_id", type=str, help="地图编号 (如 3)")
    parser.add_argument(
        "--window-size",
        type=int,
        default=64,
        help="局部窗口的像素大小 (建议 64, 96, 128)",
    )

    # 路径配置
    parser.add_argument(
        "--map-dir", type=str, default="/home/furina/code_learnning/DARE/maps_train"
    )
    parser.add_argument(
        "--expert-dir", type=str, default="obs_dynamic_maps/expert_data"
    )
    args = parser.parse_args()

    map_png = os.path.join(args.map_dir, f"{args.map_id}.png")
    expert_path = os.path.join(
        args.expert_dir, f"expert_trajectory_{args.map_id}.pkl.lz4"
    )

    if not os.path.exists(expert_path):
        print(f"❌ 找不到专家数据: {expert_path}")
        return

    # 加载底图和专家轨迹
    base_map = load_base_map(map_png)
    expert_data = load_compressed(expert_path)

    history_robot = expert_data["history_robot"]
    history_obs = expert_data["history_obs"]
    obstacles_r = expert_data["obstacles_r"]
    global_path_2d = expert_data.get("global_path_2d")

    # 设置墙壁的填充颜色 (在你的地图里，墙壁通常是暗色，我们用 0 表示最黑的墙)
    wall_pad_value = 0

    # ==========================
    # 可视化设置 (1行2列)
    # ==========================
    fig, (ax_global, ax_local) = plt.subplots(1, 2, figsize=(12, 6))
    fig.canvas.manager.set_window_title(
        f"Window Size Test: {args.window_size}x{args.window_size}"
    )

    # --- 左侧：全局视图 ---
    ax_global.imshow(base_map, cmap="gray", vmin=0, vmax=255)
    ax_global.set_title("Global View (Red Box = Ego Window)")

    # 全局参考线
    if global_path_2d is not None and len(global_path_2d) > 0:
        path_arr = np.array(global_path_2d)
        ax_global.plot(path_arr[:, 0], path_arr[:, 1], "g--", lw=1.0, alpha=0.5)

    # 绘制机器人和障碍物 (全局)
    robot_global_circle = Circle((0, 0), 3.0, color="dodgerblue", zorder=5)
    ax_global.add_patch(robot_global_circle)

    obs_global_patches = [
        Circle((0, 0), r, edgecolor="red", facecolor="none", lw=1.5)
        for r in obstacles_r
    ]
    for patch in obs_global_patches:
        ax_global.add_patch(patch)

    # 视野包围盒
    half_w = args.window_size / 2
    fov_box = Rectangle(
        (0, 0),
        args.window_size,
        args.window_size,
        edgecolor="red",
        facecolor="none",
        lw=2,
        zorder=6,
    )
    ax_global.add_patch(fov_box)

    # --- 右侧：神经网络的局部视图 (Ego-centric) ---
    ax_local.set_title(f"Neural Network Input ({args.window_size}x{args.window_size})")
    # 初始化一个空白图，稍后逐帧更新
    local_img_display = ax_local.imshow(
        np.zeros((args.window_size, args.window_size)), cmap="gray", vmin=0, vmax=255
    )

    # 在局部视图中心画出机器人 (局部视图中，机器人永远在正中心)
    robot_local_circle = Circle((half_w, half_w), 3.0, color="dodgerblue", zorder=5)
    ax_local.add_patch(robot_local_circle)

    # 局部视图里的障碍物
    obs_local_patches = [
        Circle((0, 0), r, edgecolor="red", facecolor="none", lw=1.5)
        for r in obstacles_r
    ]
    for patch in obs_local_patches:
        ax_local.add_patch(patch)

    # 局部视图里的 A* 引导点 (我们用散点表示局部视野内的引导线)
    local_path_scatter = ax_local.scatter([], [], c="lime", s=5, zorder=4)

    def update(frame_idx):
        rx, ry = history_robot[frame_idx][0], history_robot[frame_idx][1]

        # 1. 更新全局视图
        robot_global_circle.center = (rx, ry)
        fov_box.set_xy((rx - half_w, ry - half_w))

        for i, patch in enumerate(obs_global_patches):
            patch.center = (history_obs[frame_idx, i, 0], history_obs[frame_idx, i, 1])

        # 2. 更新局部视图 (抠图)
        local_window = get_ego_window(
            base_map, rx, ry, args.window_size, pad_value=wall_pad_value
        )
        local_img_display.set_data(local_window)

        # 3. 将动态小球的坐标转换到局部坐标系下
        # 公式: 局部坐标 = 全局坐标 - 机器人全局坐标 + 局部中心(half_w)
        for i, patch in enumerate(obs_local_patches):
            ox, oy = history_obs[frame_idx, i, 0], history_obs[frame_idx, i, 1]
            local_ox = ox - rx + half_w
            local_oy = oy - ry + half_w
            patch.center = (local_ox, local_oy)

        # 4. 将 A* 引导线转换到局部坐标系下 (只显示在框内的)
        if global_path_2d is not None:
            path_arr = np.array(global_path_2d)
            local_path_x = path_arr[:, 0] - rx + half_w
            local_path_y = path_arr[:, 1] - ry + half_w
            # 过滤出在局部窗口内的数据点，避免画在画布外面
            valid_idx = (
                (local_path_x >= 0)
                & (local_path_x < args.window_size)
                & (local_path_y >= 0)
                & (local_path_y < args.window_size)
            )
            local_path_scatter.set_offsets(
                np.c_[local_path_x[valid_idx], local_path_y[valid_idx]]
            )

        return (
            [robot_global_circle, fov_box, local_img_display, local_path_scatter]
            + obs_global_patches
            + obs_local_patches
        )

    total_frames = len(history_robot)
    ani = FuncAnimation(
        fig, update, frames=total_frames, interval=50, blit=False, repeat=True
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
