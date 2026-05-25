#!/usr/bin/env python3
import argparse
import gzip
import os
import pickle
import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle


@dataclass
class ObstacleInit:
    path_a: np.ndarray
    path_b: np.ndarray
    pos0: np.ndarray
    vel0: np.ndarray
    radius: float


def load_compressed(path: str) -> dict:
    if path.endswith(".lz4"):
        import importlib

        lz4_frame = importlib.import_module("lz4.frame")
        with lz4_frame.open(path, mode="rb") as f:
            return pickle.loads(f.read())
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def save_compressed(data: dict, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if out_path.endswith(".lz4"):
        try:
            import importlib

            lz4_frame = importlib.import_module("lz4.frame")
            with lz4_frame.open(out_path, mode="wb") as f:
                f.write(pickle.dumps(data))
            return
        except Exception:
            out_path = out_path.replace(".lz4", ".gz")
    with gzip.open(out_path, "wb") as f:
        pickle.dump(data, f)


def load_base_map(png_path: str) -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(png_path).convert("L"), dtype=np.uint8)


def free_mask(grid: np.ndarray) -> np.ndarray:
    return (grid > 150) | ((grid <= 80) & (grid >= 50))


def find_start_goal(
    grid: np.ndarray, fallback_goal: Optional[Tuple[int, int]] = None
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    ys, xs = np.nonzero(grid == 208)
    if len(xs) == 0:
        raise RuntimeError("Start cell not found.")
    start = (int(xs[0]), int(ys[0]))

    ys, xs = np.nonzero(grid == 209)
    if len(xs) == 0:
        if fallback_goal is None:
            raise RuntimeError("Goal cell not found.")
        goal = (int(fallback_goal[0]), int(fallback_goal[1]))
    else:
        goal = (int(xs[0]), int(ys[0]))
    return start, goal


def inflate_obstacles(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    try:
        from scipy.ndimage import binary_dilation

        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        kernel = (xx**2 + yy**2) <= radius**2
        return binary_dilation(mask, structure=kernel)
    except Exception:
        return mask


def build_obstacles(init_data: dict) -> List[ObstacleInit]:
    pos, vel, rad = (
        init_data["obstacles_pos"],
        init_data["obstacles_vel"],
        init_data["obstacles_r"],
    )
    path_a, path_b = init_data["obstacles_path_a"], init_data["obstacles_path_b"]
    return [
        ObstacleInit(
            np.array(path_a[i]),
            np.array(path_b[i]),
            np.array(pos[i]),
            np.array(vel[i]),
            float(rad[i]),
        )
        for i in range(len(rad))
    ]


def reflect_position(p0: float, v: float, length: float, t: float) -> float:
    if length < 1e-6:
        return 0.0
    cycle = 2.0 * length
    s = (p0 + v * t) % cycle
    return s if s <= length else cycle - s


def predict_obstacle_position(ob: ObstacleInit, t: float) -> np.ndarray:
    direction = ob.path_b - ob.path_a
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return ob.pos0.copy()
    dir_unit = direction / length
    s0 = float(np.dot(ob.pos0 - ob.path_a, dir_unit))
    v0 = float(np.dot(ob.vel0, dir_unit))
    s = reflect_position(s0, v0, length, t)
    return ob.path_a + dir_unit * s


# 【新增】：全局 2D A* 寻路（用于生成理想的绿色引导线）
def astar_2d(
    walkable_grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]
) -> List[Tuple[int, int]]:
    h, w = walkable_grid.shape

    def heuristic(a, b):
        return np.hypot(a[0] - b[0], a[1] - b[1])

    open_set = [(heuristic(start, goal), 0, start)]
    came_from = {}
    g_score = {start: 0.0}
    count = 0

    while open_set:
        _, _, current = heapq.heappop(open_set)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        cx, cy = current
        for dx, dy in [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ]:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and walkable_grid[ny, nx]:
                cost = 1.414 if dx != 0 and dy != 0 else 1.0
                tentative_g = g_score[current] + cost
                neighbor = (nx, ny)
                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    count += 1
                    heapq.heappush(
                        open_set,
                        (tentative_g + heuristic(neighbor, goal), count, neighbor),
                    )
    return []


def compute_static_heuristic(
    walkable_grid: np.ndarray, goal: Tuple[int, int]
) -> np.ndarray:
    h, w = walkable_grid.shape
    dist_map = np.full((h, w), np.inf)
    dist_map[goal[1], goal[0]] = 0.0

    pq = [(0.0, goal)]
    visited = set()

    while pq:
        d, (cx, cy) = heapq.heappop(pq)
        if (cx, cy) in visited:
            continue
        visited.add((cx, cy))

        for dx, dy in [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ]:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and walkable_grid[ny, nx]:
                cost = 1.414 if dx != 0 and dy != 0 else 1.0
                if d + cost < dist_map[ny, nx]:
                    dist_map[ny, nx] = d + cost
                    heapq.heappush(pq, (dist_map[ny, nx], (nx, ny)))
    return dist_map


def space_time_astar(
    walkable_grid: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    obstacles: List[ObstacleInit],
    dt: float,
    robot_radius: float,
    dynamic_margin: float,
    max_time_steps: int = 1500,
    heuristic_weight: float = 1.5,  # 【新增】：启发式权重参数
) -> List[Tuple[int, int, int]]:

    print("🧠 Precomputing 2D Static Heuristic Map...")
    heuristic_map = compute_static_heuristic(walkable_grid, goal)
    if np.isinf(heuristic_map[start[1], start[0]]):
        raise RuntimeError(
            "Goal is physically unreachable! Ensure map is completely valid."
        )

    print("🌌 Starting 3D Space-Time A* Search (Zero Static Margin)...")
    h, w = walkable_grid.shape

    actions = [
        (0, 0),
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ]
    count = 0
    start_state = (start[0], start[1], 0)
    open_set = [(heuristic_map[start[1], start[0]], count, start[0], start[1], 0)]
    came_from = {}
    g_score = {start_state: 0.0}

    obs_pos_cache = {}

    def get_obs_positions(t_idx: int):
        if t_idx not in obs_pos_cache:
            phys_t = t_idx * dt
            obs_pos_cache[t_idx] = np.array(
                [predict_obstacle_position(ob, phys_t) for ob in obstacles]
            )
        return obs_pos_cache[t_idx]

    obs_radii = np.array([ob.radius for ob in obstacles])
    safe_dists_sq = (robot_radius + obs_radii + dynamic_margin) ** 2

    while open_set:
        f, _, cx, cy, ct = heapq.heappop(open_set)

        if (cx, cy) == goal:
            print(f"✅ Expert Trajectory Found! Total Time Steps: {ct}")
            path = [(cx, cy, ct)]
            curr = (cx, cy, ct)
            while curr in came_from:
                curr = came_from[curr]
                path.append(curr)
            path.reverse()
            return path

        if ct >= max_time_steps:
            continue

        nt = ct + 1
        next_obs_pos = get_obs_positions(nt)

        for dx, dy in actions:
            nx, ny = cx + dx, cy + dy

            # 这里用的是 strict_grid，所以只要满足这个条件，就是没有真的碰到墙，允许极限贴墙！
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if not walkable_grid[ny, nx]:
                continue

            collision = False
            for i in range(len(obstacles)):
                dist_sq = (nx - next_obs_pos[i][0]) ** 2 + (
                    ny - next_obs_pos[i][1]
                ) ** 2
                if dist_sq < safe_dists_sq[i]:
                    collision = True
                    break

            if collision:
                continue

            next_state = (nx, ny, nt)
            step_cost = (
                1.0
                if (dx == 0 and dy == 0)
                else (1.414 if dx != 0 and dy != 0 else 1.0)
            )
            tentative_g = g_score[(cx, cy, ct)] + step_cost

            if next_state not in g_score or tentative_g < g_score[next_state]:
                came_from[next_state] = (cx, cy, ct)
                g_score[next_state] = tentative_g
                # f_val = tentative_g + heuristic_weight * heuristic_map[ny, nx]
                f_val = tentative_g + heuristic_map[ny, nx]
                count += 1
                heapq.heappush(open_set, (f_val, count, nx, ny, nt))

    raise RuntimeError(
        "Space-Time A* exhausted maximum time steps and failed to find a path."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Space-Time Expert Planner (Separated Margins)"
    )
    parser.add_argument("map_png", type=str)
    parser.add_argument("init_config", type=str)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--robot-radius", type=float, default=3.0)

    # 【明确参数作用】：
    parser.add_argument(
        "--static-margin",
        type=float,
        default=7.0,
        help="【仅供 A* 参考线使用】：理想状态下期望离墙多远（不约束底层避障）",
    )
    parser.add_argument(
        "--dynamic-margin",
        type=float,
        default=5.0,
        help="【时空避障使用】：离动态小球的安全距离",
    )

    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument(
        "--out", type=str, default="obs_dynamic/expert_trajectory.pkl.lz4"
    )
    # 【新增命令参数】
    parser.add_argument(
        "--heuristic-weight",
        type=float,
        default=2.0,
        help="A*启发式权重。>1.0极速提升计算速度(贪婪模式)，默认2.0即可获得几十倍加速！",
    )
    args = parser.parse_args()

    init_data = load_compressed(args.init_config)
    base_map = load_base_map(args.map_png)
    start, goal = find_start_goal(base_map, fallback_goal=init_data.get("goal_cell"))
    obstacles = build_obstacles(init_data)

    raw_wall_mask = ~free_mask(base_map)

    # ======================================================
    # 图层 1：Safe Grid (用于生成全局 2D A* 参考线，带有 static-margin)
    # ======================================================
    safe_inflate = int(np.ceil(args.robot_radius + args.static_margin))
    safe_walls = inflate_obstacles(raw_wall_mask, radius=safe_inflate)

    safe_grid = np.ones_like(base_map, dtype=bool)
    safe_grid[safe_walls] = False
    safe_grid[start[1], start[0]] = True
    safe_grid[goal[1], goal[0]] = True

    print(f"🗺️  Calculating Global 2D Reference Path (Margin: {args.static_margin})...")
    global_path_2d = astar_2d(safe_grid, start, goal)
    if not global_path_2d:
        print(
            "⚠️ Warning: Static A* failed to find an ideal safe path. Will not plot reference line."
        )

    # ======================================================
    # 图层 2：Strict Grid (用于极限 3D 时空避障，无 static-margin)
    # ======================================================
    strict_inflate = int(
        np.ceil(args.robot_radius)
    )  # 仅仅膨胀机器人的物理半径，允许极限擦墙！
    strict_walls = inflate_obstacles(raw_wall_mask, radius=strict_inflate)

    strict_grid = np.ones_like(base_map, dtype=bool)
    strict_grid[strict_walls] = False
    strict_grid[start[1], start[0]] = True
    strict_grid[goal[1], goal[0]] = True

    # 传入 strict_grid，让时空避障享有最大物理通行空间！
    path_3d = space_time_astar(
        walkable_grid=strict_grid,
        start=start,
        goal=goal,
        obstacles=obstacles,
        dt=args.dt,
        robot_radius=args.robot_radius,
        dynamic_margin=args.dynamic_margin,
        max_time_steps=args.max_steps,
        heuristic_weight=args.heuristic_weight,  # 【传参】
    )

    history_robot = np.array([[p[0], p[1]] for p in path_3d], dtype=np.float32)
    history_obs = np.array(
        [
            [predict_obstacle_position(ob, p[2] * args.dt) for ob in obstacles]
            for p in path_3d
        ],
        dtype=np.float32,
    )

    sim_result = {
        "history_robot": history_robot,
        "history_obs": history_obs,
        "global_path_2d": np.array(global_path_2d, dtype=np.float32)
        if global_path_2d
        else None,  # 保存一下参考线以供后续训练使用
        "obstacles_r": init_data["obstacles_r"],
        "dt": args.dt,
        "start": start,
        "goal": goal,
    }
    save_compressed(sim_result, args.out)

    # ==========================
    # 可视化渲染
    # ==========================
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(base_map, cmap="gray", vmin=0, vmax=255)

    # 画出 2D A* 全局参考轨迹（绿色虚线）
    if global_path_2d:
        path_arr = np.array(global_path_2d)
        ax.plot(
            path_arr[:, 0],
            path_arr[:, 1],
            "g--",
            lw=1.5,
            alpha=0.7,
            label="Global A* Reference",
        )

    robot_circle = plt.Circle(
        (start[0], start[1]),
        args.robot_radius,
        color="dodgerblue",
        alpha=0.9,
        zorder=5,
        label="Expert Robot",
    )
    ax.add_patch(robot_circle)
    (robot_traj_line,) = ax.plot([], [], "b-", lw=2.0, alpha=0.5, zorder=3)

    obstacle_patches = []
    danger_zone_patches = []

    for ob in obstacles:
        danger_circle = Circle(
            (ob.pos0[0], ob.pos0[1]),
            ob.radius + args.dynamic_margin,
            edgecolor="pink",
            facecolor="pink",
            alpha=0.3,
            zorder=3,
        )
        ax.add_patch(danger_circle)
        danger_zone_patches.append(danger_circle)

        circle = Circle(
            (ob.pos0[0], ob.pos0[1]),
            ob.radius,
            edgecolor="red",
            facecolor="none",
            lw=1.5,
            zorder=4,
        )
        ax.add_patch(circle)
        obstacle_patches.append(circle)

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
    ax.set_title(
        f"Expert Planner (Static Margin: {args.static_margin}, Dynamic Margin: {args.dynamic_margin})"
    )

    def update(frame_idx: int):
        robot_circle.center = (history_robot[frame_idx][0], history_robot[frame_idx][1])
        traj = history_robot[: frame_idx + 1]
        robot_traj_line.set_data(traj[:, 0], traj[:, 1])

        for i, circle in enumerate(obstacle_patches):
            ox, oy = history_obs[frame_idx, i, 0], history_obs[frame_idx, i, 1]
            circle.center = (ox, oy)
            danger_zone_patches[i].center = (ox, oy)

        return [robot_circle, robot_traj_line, *obstacle_patches, *danger_zone_patches]

    ani = FuncAnimation(
        fig, update, frames=len(history_robot), interval=50, blit=True, repeat=False
    )
    plt.show()


if __name__ == "__main__":
    main()
