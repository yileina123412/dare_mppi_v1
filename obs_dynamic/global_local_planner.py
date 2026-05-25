#!/usr/bin/env python3
import argparse
import gzip
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from scipy.spatial import cKDTree

try:
    import casadi as ca
except Exception as exc:
    raise RuntimeError("CasADi is required for MPC. Install casadi first.") from exc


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


def inflate_obstacles_for_astar(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    try:
        from scipy.ndimage import binary_dilation

        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        kernel = (xx**2 + yy**2) <= radius**2
        return binary_dilation(mask, structure=kernel)
    except Exception:
        return mask


def astar(
    grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]
) -> List[Tuple[int, int]]:
    h, w = grid.shape
    walkable = free_mask(grid)

    # 强制让起终点可通行，防止因膨胀导致 A* 报错无法起步
    walkable[start[1], start[0]] = True
    walkable[goal[1], goal[0]] = True

    def heuristic(a, b):
        return np.hypot(a[0] - b[0], a[1] - b[1])

    open_set = {start}
    came_from = {}
    g_score = {start: 0.0}
    f_score = {start: heuristic(start, goal)}
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    while open_set:
        current = min(open_set, key=lambda n: f_score.get(n, float("inf")))
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path
        open_set.remove(current)
        cx, cy = current
        for dx, dy in neighbors:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if not walkable[ny, nx]:
                continue
            tentative = g_score[current] + np.hypot(dx, dy)
            neighbor = (nx, ny)
            if tentative < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                f_score[neighbor] = tentative + heuristic(neighbor, goal)
                open_set.add(neighbor)
    raise RuntimeError("A* failed to find a global path.")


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


def predict_obstacles_at_time(
    obstacles: List[ObstacleInit], t0: float, dt: float, horizon: int
) -> np.ndarray:
    obs_traj = np.zeros((horizon, len(obstacles), 2), dtype=np.float32)
    for k in range(horizon):
        t = t0 + (k + 1) * dt
        for i, ob in enumerate(obstacles):
            obs_traj[k, i] = predict_obstacle_position(ob, t)
    return obs_traj


def current_obstacle_positions(obstacles: List[ObstacleInit], t: float) -> np.ndarray:
    return np.array(
        [predict_obstacle_position(ob, t) for ob in obstacles], dtype=np.float32
    )


def build_reference_traj(
    path: List[Tuple[int, int]],
    pos: np.ndarray,
    horizon: int,
    expected_speed: float,
    dt: float,
) -> np.ndarray:
    if not path:
        return np.repeat(pos[None, :], horizon + 1, axis=0)
    path_arr = np.array(path, dtype=np.float32)
    dists = np.sum((path_arr - pos[None, :]) ** 2, axis=1)
    idx0 = int(np.argmin(dists))
    ref = []
    ds = max(1.0, expected_speed * dt * 0.8)
    for k in range(horizon + 1):
        idx = min(len(path_arr) - 1, idx0 + int(k * ds) + 2)
        ref.append(path_arr[idx])
    return np.array(ref, dtype=np.float32)


def setup_parameterized_mpc(
    bounds: Tuple[float, float, float, float],
    dt: float,
    horizon: int,
    num_obs: int,
    n_walls: int,
    r_robot: float,
    obs_r: np.ndarray,
    margin: float,
    v_max: float,
):
    x_min, x_max, y_min, y_max = bounds

    X = ca.SX.sym("X", 2, horizon + 1)
    V = ca.SX.sym("V", 2, horizon)
    # 【核心修复】：引入软约束的松弛变量 Eps，保证求解器永远不会因为避障冲突而无解崩溃！
    Eps = ca.SX.sym("Eps", horizon)

    P_start = ca.SX.sym("P_start", 2)
    P_ref = ca.SX.sym("P_ref", 2, horizon + 1)
    P_obs = ca.SX.sym("P_obs", 2, horizon * num_obs)
    P_walls = ca.SX.sym("P_walls", 2, n_walls)

    cost = 0
    # 松弛变量的巨大惩罚：能不碰就不碰，碰了就要扣大分
    cost += 100000.0 * ca.sum1(Eps)

    for k in range(horizon):
        cost += 5.0 * ca.sumsqr(X[:, k + 1] - P_ref[:, k + 1])
        cost += 0.5 * ca.sumsqr(V[:, k])
        if k > 0:
            cost += 2.0 * ca.sumsqr(V[:, k] - V[:, k - 1])

    g, lbg, ubg = [], [], []

    g.append(X[:, 0] - P_start)
    lbg += [0.0, 0.0]
    ubg += [0.0, 0.0]

    # 松弛变量必须非负
    for k in range(horizon):
        g.append(Eps[k])
        lbg.append(0.0)
        ubg.append(ca.inf)

    for k in range(horizon):
        g.append(X[:, k + 1] - (X[:, k] + V[:, k] * dt))
        lbg += [0.0, 0.0]
        ubg += [0.0, 0.0]
        g.append(X[0, k + 1])
        lbg.append(x_min)
        ubg.append(x_max)
        g.append(X[1, k + 1])
        lbg.append(y_min)
        ubg.append(y_max)
        g.append(ca.sumsqr(V[:, k]))
        lbg.append(0.0)
        ubg.append(float(v_max) ** 2)

        # 动态障碍物避让（加入松弛变量 Eps）
        for i in range(num_obs):
            ox = P_obs[0, k * num_obs + i]
            oy = P_obs[1, k * num_obs + i]
            min_dist = (r_robot + float(obs_r[i]) + margin) ** 2
            g.append((X[0, k + 1] - ox) ** 2 + (X[1, k + 1] - oy) ** 2 + Eps[k])
            lbg.append(min_dist)
            ubg.append(ca.inf)

        # 静态墙壁雷达避让（加入松弛变量 Eps）
        static_margin = (r_robot + margin) ** 2
        for w in range(n_walls):
            wx = P_walls[0, w]
            wy = P_walls[1, w]
            g.append((X[0, k + 1] - wx) ** 2 + (X[1, k + 1] - wy) ** 2 + Eps[k])
            lbg.append(static_margin)
            ubg.append(ca.inf)

    # 将 Eps 加入优化变量 X 矩阵
    opt_vars = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(V, -1, 1), Eps)
    nlp = {
        "x": opt_vars,
        "f": cost,
        "g": ca.vertcat(*g),
        "p": ca.vertcat(
            P_start,
            ca.reshape(P_ref, -1, 1),
            ca.reshape(P_obs, -1, 1),
            ca.reshape(P_walls, -1, 1),
        ),
    }
    opts = {
        "ipopt.print_level": 0,
        "print_time": 0,
        "ipopt.max_iter": 300,
        "ipopt.acceptable_tol": 1e-1,
    }
    solver = ca.nlpsol("solver", "ipopt", nlp, opts)
    return solver, lbg, ubg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MPC with Slack Variables (No Twitching)"
    )
    parser.add_argument("map_png", type=str)
    parser.add_argument("init_config", type=str)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--robot-radius", type=float, default=3.0)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--vmax", type=float, default=12.0)
    parser.add_argument(
        "--out", type=str, default="obs_dynamic/simulation_result.pkl.lz4"
    )
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--goal-tol", type=float, default=6.0)
    args = parser.parse_args()

    init_data = load_compressed(args.init_config)
    base_map = load_base_map(args.map_png)
    start, goal = find_start_goal(base_map, fallback_goal=init_data.get("goal_cell"))

    raw_wall_mask = ~free_mask(base_map)
    wall_ys, wall_xs = np.nonzero(raw_wall_mask)
    wall_points = np.column_stack((wall_xs, wall_ys)) if len(wall_ys) > 0 else None
    wall_tree = cKDTree(wall_points) if wall_points is not None else None
    N_WALLS = 60

    # 【核心修复】：A* 的膨胀半径必须覆盖机器人半径+Margin，防止引导线过于贴墙！
    astar_inflate = int(np.ceil(args.robot_radius + args.margin + 1.0))
    inflated_for_astar = inflate_obstacles_for_astar(
        raw_wall_mask, radius=astar_inflate
    )
    astar_grid = base_map.copy()
    astar_grid[inflated_for_astar] = 0
    path = astar(astar_grid, start, goal)

    obstacles = build_obstacles(init_data)
    obs_r = init_data["obstacles_r"]
    bounds = (0.0, float(base_map.shape[1] - 1), 0.0, float(base_map.shape[0] - 1))

    print("🚀 Compiling CasADi MPC Engine with Slack Variables...")
    solver, lbg, ubg = setup_parameterized_mpc(
        bounds,
        args.dt,
        args.horizon,
        len(obstacles),
        N_WALLS,
        args.robot_radius,
        obs_r,
        args.margin,
        args.vmax,
    )

    robot_pos = np.array(start, dtype=np.float32)
    history_robot, history_obs = (
        [robot_pos.copy()],
        [current_obstacle_positions(obstacles, 0.0)],
    )
    t = 0.0

    # 更新 x0_guess 的尺寸，包含 Eps 的数量 (horizon)
    nx = 2 * (args.horizon + 1) + 2 * args.horizon + args.horizon
    x0_guess = np.zeros((nx, 1), dtype=np.float32)

    print("🏎️ Start Local Navigation & Avoidance...")
    for step in range(args.max_steps):
        if (
            np.linalg.norm(robot_pos - np.array(goal, dtype=np.float32))
            <= args.goal_tol
        ):
            print(f"🏁 Goal reached gracefully at step {step}!")
            break

        if wall_tree is not None:
            _, idxs = wall_tree.query(robot_pos, k=N_WALLS)
            local_walls = (
                wall_points[idxs].T
                if isinstance(idxs, np.ndarray)
                else np.array([wall_points[idxs]]).T
            )
        else:
            local_walls = np.ones((2, N_WALLS)) * -1000.0

        obs_traj = predict_obstacles_at_time(obstacles, t, args.dt, args.horizon)
        flat_obs = obs_traj.transpose((2, 0, 1)).reshape((2, -1))
        ref_traj = build_reference_traj(
            path, robot_pos, args.horizon, args.vmax, args.dt
        )

        p_val = np.concatenate(
            [robot_pos, ref_traj.T.flatten(), flat_obs.flatten(), local_walls.flatten()]
        )

        try:
            sol = solver(x0=x0_guess, lbg=lbg, ubg=ubg, p=p_val)
            x0_guess = np.array(sol["x"])
            # 提取速度指令
            v_seq = (
                x0_guess[
                    2 * (args.horizon + 1) : 2 * (args.horizon + 1) + 2 * args.horizon
                ]
                .reshape((2, args.horizon))
                .T
            )
            v_cmd = v_seq[0]
        except Exception:
            # 引入松弛变量后，原则上永远不会进这里，除非发生了极端数值错误
            print(f"⚠️ [Step {step}] Mathematical failure! Fallback to stop.")
            v_cmd = np.zeros(2, dtype=np.float32)

        robot_pos = robot_pos + v_cmd * args.dt
        t += args.dt
        history_robot.append(robot_pos.copy())
        history_obs.append(current_obstacle_positions(obstacles, t))

    sim_result = {
        "history_robot": np.array(history_robot, dtype=np.float32),
        "history_obs": np.array(history_obs, dtype=np.float32),
        "obstacles_r": obs_r,
        "path": np.array(path, dtype=np.float32),
        "start": start,
        "goal": goal,
    }
    save_compressed(sim_result, args.out)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(base_map, cmap="gray", vmin=0, vmax=255)
    path_arr = np.array(path, dtype=np.float32)
    ax.plot(
        path_arr[:, 0],
        path_arr[:, 1],
        "g--",
        lw=1.5,
        alpha=0.5,
        label="A* Global Route",
    )

    robot_circle = plt.Circle(
        (start[0], start[1]),
        args.robot_radius,
        color="dodgerblue",
        alpha=0.8,
        zorder=5,
        label="MPC Robot",
    )
    ax.add_patch(robot_circle)
    (robot_traj_line,) = ax.plot([], [], "b-", lw=2.0, alpha=0.8, zorder=3)

    obstacle_patches = []
    for ob in obstacles:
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

    ax.scatter([start[0]], [start[1]], c="cyan", s=100, edgecolors="black", zorder=2)
    ax.scatter(
        [goal[0]],
        [goal[1]],
        c="lime",
        s=150,
        marker="X",
        edgecolors="black",
        zorder=2,
        label="Goal",
    )
    ax.legend(loc="upper right")
    ax.set_title("Robust MPC with Soft Constraints")

    def update(frame_idx: int):
        robot_circle.center = (history_robot[frame_idx][0], history_robot[frame_idx][1])
        traj = np.array(history_robot[: frame_idx + 1])
        robot_traj_line.set_data(traj[:, 0], traj[:, 1])
        for i, circle in enumerate(obstacle_patches):
            circle.center = (
                float(history_obs[frame_idx][i, 0]),
                float(history_obs[frame_idx][i, 1]),
            )
        return [robot_circle, robot_traj_line, *obstacle_patches]

    ani = FuncAnimation(
        fig, update, frames=len(history_robot), interval=50, blit=True, repeat=False
    )
    plt.show()


if __name__ == "__main__":
    main()
