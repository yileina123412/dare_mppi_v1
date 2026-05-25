#!/usr/bin/env python3
import argparse
import gzip
import os
import pickle
import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

try:
    from scipy.ndimage import binary_dilation
except ImportError:
    binary_dilation = None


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
    if radius <= 0 or binary_dilation is None:
        return mask
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    kernel = (xx**2 + yy**2) <= radius**2
    return binary_dilation(mask, structure=kernel)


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


# 【纯净版 2D A*】：专门用来在安全区内找出最完美的参考轨迹
def astar_2d_reference(
    safe_grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]
) -> List[Tuple[int, int]]:
    h, w = safe_grid.shape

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
            if 0 <= nx < w and 0 <= ny < h and safe_grid[ny, nx]:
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


# 【全局静态启发式】：基于地形代价的 Dijkstra 预演，确保引导方向绝对正确
def compute_static_heuristic(costmap: np.ndarray, goal: Tuple[int, int]) -> np.ndarray:
    h, w = costmap.shape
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
            if 0 <= nx < w and 0 <= ny < h and not np.isinf(costmap[ny, nx]):
                step_cost = (1.414 if dx != 0 and dy != 0 else 1.0) * costmap[ny, nx]
                if d + step_cost < dist_map[ny, nx]:
                    dist_map[ny, nx] = d + step_cost
                    heapq.heappush(pq, (dist_map[ny, nx], (nx, ny)))
    return dist_map


# 【极速 3D 避障核心】：融合预计算哈希图与走廊掩码
# 【极速 3D 避障核心】：融合预计算哈希图与走廊掩码（带过期节点拦截）
def space_time_astar(
    costmap: np.ndarray,
    danger_grid: np.ndarray,
    corridor_mask: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    dt: float,
    wait_cost: float,
    heuristic_weight: float,
    max_time_steps: int,
) -> List[Tuple[int, int, int]]:

    print("🧠 Precomputing Costmap-based Heuristic...")
    heuristic_map = compute_static_heuristic(costmap, goal)
    if np.isinf(heuristic_map[start[1], start[0]]):
        raise RuntimeError(
            "Goal is physically unreachable! Ensure map is completely valid."
        )

    print("🌌 Starting 3D Space-Time A* Search (Ultra-Fast Corridor Mode)...")
    h, w = costmap.shape

    actions = [
        (0, 0),  # Wait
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

    # 【修改 1】：在元组的第二个位置加入 0.0 (代表初始的 current_g)
    open_set = [
        (
            heuristic_map[start[1], start[0]] * heuristic_weight,
            0.0,
            count,
            start[0],
            start[1],
            0,
        )
    ]
    came_from = {}
    g_score = {start_state: 0.0}

    while open_set:
        # 【修改 2】：解包时接住 current_g
        f, current_g, _, cx, cy, ct = heapq.heappop(open_set)

        # 【核心防御机制】：拦截过期节点！如果弹出的代价比记录的还要大，说明它是劣质冗余路径，直接丢弃！
        if current_g > g_score.get((cx, cy, ct), float("inf")):
            continue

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

        for dx, dy in actions:
            nx, ny = cx + dx, cy + dy

            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if not corridor_mask[ny, nx]:
                continue
            if np.isinf(costmap[ny, nx]):
                continue
            if danger_grid[nt, ny, nx]:
                continue

            if dx == 0 and dy == 0:
                step_cost = wait_cost
            else:
                base_dist = 1.414 if dx != 0 and dy != 0 else 1.0
                step_cost = base_dist * costmap[ny, nx]

            tentative_g = g_score[(cx, cy, ct)] + step_cost

            next_state = (nx, ny, nt)
            if next_state not in g_score or tentative_g < g_score[next_state]:
                came_from[next_state] = (cx, cy, ct)
                g_score[next_state] = tentative_g
                f_val = tentative_g + heuristic_weight * heuristic_map[ny, nx]
                count += 1

                # 【修改 3】：压入队列时，把 tentative_g 作为 current_g 传进去
                heapq.heappush(open_set, (f_val, tentative_g, count, nx, ny, nt))

    raise RuntimeError(
        "Space-Time A* exhausted maximum time steps and failed to find a path."
    )


def main() -> None:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Space-Time Expert Planner (Ultra-Fast Corridor Tracking)"
    )

    # 【优化1】：核心目标参数，既可以是 "1" 也可以是 "/path/to/1.png"
    parser.add_argument(
        "target", type=str, help="地图编号(如 '1') 或 PNG文件的完整路径"
    )

    # 【优化2】：配置默认文件夹。如果以后文件夹换了位置，直接在这里改默认值即可
    parser.add_argument(
        "--map-dir",
        type=str,
        default="/home/furina/code_learnning/DARE/maps_test",
        help="默认底图文件夹",
    )
    parser.add_argument(
        "--init-dir",
        type=str,
        default="obs_dynamic_maps_test/maps",
        help="默认动态障碍物配置文件夹",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="obs_dynamic_maps_test/expert_data",
        help="生成的专家轨迹保存文件夹",
    )

    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--robot-radius", type=float, default=3.0)

    # 安全边距
    parser.add_argument(
        "--static-margin", type=float, default=7.0, help="期望的离墙安全距离"
    )
    parser.add_argument(
        "--dynamic-margin", type=float, default=5.0, help="离动态小球的安全距离"
    )

    # 控制走廊和代价博弈
    parser.add_argument(
        "--corridor-radius",
        type=int,
        default=30,
        help="允许绕路的最大像素范围 (走廊宽度)",
    )
    parser.add_argument(
        "--path-cost", type=float, default=1.0, help="走在理想轨迹上的基础代价"
    )
    parser.add_argument(
        "--detour-cost", type=float, default=1.2, help="偏离轨迹(绕路)的惩罚代价"
    )
    parser.add_argument(
        "--wait-cost",
        type=float,
        default=2.5,
        help="原地等待的惩罚代价(> 绕路代价时优先绕路)",
    )

    parser.add_argument(
        "--heuristic-weight",
        type=float,
        default=2.0,
        help="A*贪婪权重(>1.0极速提升计算速度)",
    )
    parser.add_argument("--max-steps", type=int, default=1500)
    args = parser.parse_args()

    # ==========================================
    # 【智能路径解析逻辑】
    # ==========================================
    if args.target.endswith(".png"):
        # 传入的是完整路径，例如 /home/.../2.png
        map_png = args.target
        # 提取基础文件名，例如 "2"
        map_id = os.path.splitext(os.path.basename(map_png))[0]
    else:
        # 传入的是数字编号，例如 "1"
        map_id = args.target
        map_png = os.path.join(args.map_dir, f"{map_id}.png")

    init_config = os.path.join(args.init_dir, f"dynamic_init_{map_id}.pkl.lz4")
    out_path = os.path.join(args.out_dir, f"expert_trajectory_{map_id}.pkl.lz4")

    print(f"📂 正在加载底图: {map_png}")
    print(f"📂 正在加载配置: {init_config}")
    print(f"💾 输出保存至: {out_path}")
    print("-" * 50)

    # 检查文件是否存在，防止拼错报错不清晰
    if not os.path.exists(map_png):
        raise FileNotFoundError(f"找不到底图文件: {map_png}")
    if not os.path.exists(init_config):
        raise FileNotFoundError(f"找不到动态障碍物配置文件: {init_config}")

    init_data = load_compressed(init_config)
    base_map = load_base_map(map_png)
    start, goal = find_start_goal(base_map, fallback_goal=init_data.get("goal_cell"))
    obstacles = build_obstacles(init_data)
    raw_wall_mask = ~free_mask(base_map)

    h, w = base_map.shape

    # 1. 构建 Safe Grid (求 2D 全局路径用)
    safe_inflate = int(np.ceil(args.robot_radius + args.static_margin))
    safe_walls = inflate_obstacles(raw_wall_mask, radius=safe_inflate)
    safe_grid = np.ones_like(base_map, dtype=bool)
    safe_grid[safe_walls] = False
    safe_grid[start[1], start[0]] = True
    safe_grid[goal[1], goal[0]] = True

    # 2. 构建 Strict Grid (绝对不可跨越的物理墙壁)
    strict_inflate = int(np.ceil(args.robot_radius))
    strict_walls = inflate_obstacles(raw_wall_mask, radius=strict_inflate)
    strict_grid = np.ones_like(base_map, dtype=bool)
    strict_grid[strict_walls] = False
    strict_grid[start[1], start[0]] = True
    strict_grid[goal[1], goal[0]] = True

    # 3. 提取全局参考轨迹
    print("🗺️  Calculating Global 2D Reference Path...")
    global_path_2d = astar_2d_reference(safe_grid, start, goal)

    # 4. 生成时空走廊掩码 (Corridor Mask)
    print("🛤️  Generating Spatial Corridor...")
    path_mask = np.zeros_like(base_map, dtype=bool)
    if global_path_2d:
        for px, py in global_path_2d:
            path_mask[py, px] = True
        corridor_mask = inflate_obstacles(path_mask, radius=args.corridor_radius)
    else:
        corridor_mask = np.ones_like(base_map, dtype=bool)
        path_mask[start[1], start[0]] = True
        path_mask[goal[1], goal[0]] = True

    # 5. 预计算 3D 碰撞哈希表 (Danger Grid)
    print("⏳ Precomputing 3D Dynamic Obstacle Collision Hash Table (O(1) checks)...")
    max_t = args.max_steps + 1
    danger_grid = np.zeros((max_t, h, w), dtype=bool)

    safe_radii = [
        ob.radius + args.dynamic_margin + args.robot_radius for ob in obstacles
    ]

    for t_idx in range(max_t):
        phys_t = t_idx * args.dt
        for i, ob in enumerate(obstacles):
            pos = predict_obstacle_position(ob, phys_t)
            r_safe = safe_radii[i]
            r_int = int(np.ceil(r_safe))

            cx, cy = int(pos[0]), int(pos[1])
            y_min, y_max = max(0, cy - r_int), min(h, cy + r_int + 1)
            x_min, x_max = max(0, cx - r_int), min(w, cx + r_int + 1)

            if y_max > y_min and x_max > x_min:
                yy, xx = np.ogrid[y_min:y_max, x_min:x_max]
                mask = (xx - pos[0]) ** 2 + (yy - pos[1]) ** 2 <= r_safe**2
                danger_grid[t_idx, y_min:y_max, x_min:x_max] |= mask

    # 6. 构建博弈代阶梯 (Costmap)
    costmap = np.full((h, w), np.inf)
    costmap[strict_grid] = args.detour_cost
    costmap[path_mask & strict_grid] = args.path_cost

    # 7. 运行极速 3D 避障
    path_3d = space_time_astar(
        costmap=costmap,
        danger_grid=danger_grid,
        corridor_mask=corridor_mask,
        start=start,
        goal=goal,
        dt=args.dt,
        wait_cost=args.wait_cost,
        heuristic_weight=args.heuristic_weight,
        max_time_steps=args.max_steps,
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
        else None,
        "obstacles_r": init_data["obstacles_r"],
        "dt": args.dt,
        "start": start,
        "goal": goal,
    }
    save_compressed(sim_result, out_path)
    t1 = time.perf_counter()
    print(f"⏱️ 总运行时间: {t1 - t0:.3f} s")
    # ==========================
    # 可视化渲染
    # ==========================
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(base_map, cmap="gray", vmin=0, vmax=255)

    if global_path_2d:
        path_arr = np.array(global_path_2d)
        ax.plot(
            path_arr[:, 0],
            path_arr[:, 1],
            "g--",
            lw=1.5,
            alpha=0.7,
            label="2D Ideal Reference",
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
    ax.set_title(f"Space-Time Expert (Ultra-Fast Corridor Tracking)")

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
