#!/usr/bin/env python3
import argparse
import os
import pickle
import gzip
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle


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


def main():
    parser = argparse.ArgumentParser(description="DARE 专家轨迹结果单图可视化复盘工具")
    # 核心目标数字
    parser.add_argument("map_id", type=str, help="想要复盘查看的地图/数据编号 (例如 3)")

    # 默认路径配置（与你的批量脚本完全对应）
    parser.add_argument(
        "--map-dir",
        type=str,
        default="/home/furina/code_learnning/DARE/maps_train",
        help="默认底图文件夹",
    )
    parser.add_argument(
        "--init-dir",
        type=str,
        default="obs_dynamic_maps/maps",
        help="默认动态障碍物配置文件夹",
    )
    parser.add_argument(
        "--expert-dir",
        type=str,
        default="obs_dynamic_maps/expert_data",
        help="生成的专家轨迹保存文件夹",
    )
    parser.add_argument("--robot-radius", type=float, default=3.0, help="机器人半径")
    parser.add_argument(
        "--dynamic-margin", type=float, default=5.0, help="离动态小球的安全距离"
    )
    args = parser.parse_args()

    # 自动拼装三要素文件路径
    map_png = os.path.join(args.map_dir, f"{args.map_id}.png")
    init_config = os.path.join(args.init_dir, f"dynamic_init_{args.map_id}.pkl.lz4")
    expert_path = os.path.join(
        args.expert_dir, f"expert_trajectory_{args.map_id}.pkl.lz4"
    )

    print(f"🎬 正在准备复盘 Map {args.map_id} 的专家规划路线...")
    print(f"  🖼️  底图: {map_png}")
    print(f"  🥎 障碍物配置: {init_config}")
    print(f"  🏁 专家轨迹: {expert_path}")
    print("-" * 50)

    # 绝不容忍文件缺失
    if not os.path.exists(map_png):
        raise FileNotFoundError(f"未找到底图文件: {map_png}")
    if not os.path.exists(init_config):
        raise FileNotFoundError(
            f"未找到障碍物配置文件 (请确保运行了环境生成): {init_config}"
        )
    if not os.path.exists(expert_path):
        raise FileNotFoundError(
            f"未找到专家轨迹文件 (该ID可能由于超时失败或尚未生成): {expert_path}"
        )

    # 加载数据
    base_map = load_base_map(map_png)
    expert_data = load_compressed(expert_path)

    # 从保存的专家结果里提取出时空历史记录
    history_robot = expert_data["history_robot"]
    history_obs = expert_data["history_obs"]
    global_path_2d = expert_data.get("global_path_2d")
    obstacles_r = expert_data["obstacles_r"]
    start = expert_data["start"]
    goal = expert_data["goal"]

    total_frames = len(history_robot)
    print(f"📊 数据加载成功！该专家轨迹总计包含 {total_frames} 帧。正在渲染动画窗口...")

    # ==========================================
    # 开始构建 Matplotlib 绘图逻辑
    # ==========================================
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(base_map, cmap="gray", vmin=0, vmax=255)

    # 1. 绘制 2D 全局理想参考线（绿色虚线）
    if global_path_2d is not None and len(global_path_2d) > 0:
        path_arr = np.array(global_path_2d)
        ax.plot(
            path_arr[:, 0],
            path_arr[:, 1],
            "g--",
            lw=1.5,
            alpha=0.7,
            label="2D Ideal Reference",
        )

    # 2. 初始化 专家机器人（蓝色圆形）与其实时运动轨迹尾巴（蓝色实线）
    robot_circle = plt.Circle(
        (history_robot[0][0], history_robot[0][1]),
        args.robot_radius,
        color="dodgerblue",
        alpha=0.9,
        zorder=5,
        label="Expert Robot",
    )
    ax.add_patch(robot_circle)
    (robot_traj_line,) = ax.plot(
        [], [], "b-", lw=2.0, alpha=0.6, zorder=3, label="Actual Trajectory"
    )

    # 3. 初始化所有动态障碍物（红色圆圈）与膨胀危险区（粉色半透明光环）
    obstacle_patches = []
    danger_zone_patches = []
    num_obstacles = history_obs.shape[1]

    for i in range(num_obstacles):
        # 危险膨胀圈
        danger_circle = Circle(
            (history_obs[0, i, 0], history_obs[0, i, 1]),
            obstacles_r[i] + args.dynamic_margin,
            edgecolor="pink",
            facecolor="pink",
            alpha=0.3,
            zorder=3,
        )
        ax.add_patch(danger_circle)
        danger_zone_patches.append(danger_circle)

        # 核心障碍物实体圈
        circle = Circle(
            (history_obs[0, i, 0], history_obs[0, i, 1]),
            obstacles_r[i],
            edgecolor="red",
            facecolor="none",
            lw=1.5,
            zorder=4,
        )
        ax.add_patch(circle)
        obstacle_patches.append(circle)

    # 4. 标注起点与终点标志
    ax.scatter(
        [start[0]],
        [start[1]],
        c="cyan",
        s=100,
        edgecolors="black",
        zorder=6,
        label="Start",
    )
    ax.scatter(
        [goal[0]],
        [goal[1]],
        c="lime",
        s=150,
        marker="X",
        edgecolors="black",
        zorder=6,
        label="Goal",
    )

    ax.legend(loc="upper right")
    ax.set_title(f"Space-Time Expert Recovery (Map ID: {args.map_id})")

    # 5. 帧动画核心刷新函数
    def update(frame_idx: int):
        # 更新机器人的实时圆心位置
        rx, ry = history_robot[frame_idx][0], history_robot[frame_idx][1]
        robot_circle.center = (rx, ry)

        # 延长尾巴轨迹线
        traj = history_robot[: frame_idx + 1]
        robot_traj_line.set_data(traj[:, 0], traj[:, 1])

        # 更新当前帧所有动态小球的位置
        for i in range(num_obstacles):
            ox, oy = history_obs[frame_idx, i, 0], history_obs[frame_idx, i, 1]
            obstacle_patches[i].center = (ox, oy)
            danger_zone_patches[i].center = (ox, oy)

        return [robot_circle, robot_traj_line, *obstacle_patches, *danger_zone_patches]

    # 拉起动画，为了能看清动作，interval 设定为 50ms (每秒20帧速率)
    ani = FuncAnimation(
        fig, update, frames=total_frames, interval=50, blit=True, repeat=False
    )
    plt.show()


if __name__ == "__main__":
    main()
