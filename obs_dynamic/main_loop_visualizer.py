#!/usr/bin/env python3
import argparse
import gzip
import os
import pickle
import sys
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

sys.path.append(os.path.dirname(__file__))

from global_local_planner import (
    astar,
    choose_lookahead,
    free_mask,
    inflate_obstacles,
    load_base_map,
    solve_mpc,
)


@dataclass
class ObstacleState:
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    path_a: np.ndarray
    path_b: np.ndarray


def load_compressed(path: str) -> dict:
    if path.endswith(".lz4"):
        import importlib

        lz4_frame = importlib.import_module("lz4.frame")
        with lz4_frame.open(path, mode="rb") as f:
            return pickle.loads(f.read())
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def build_obstacles(init_data: dict) -> List[ObstacleState]:
    pos = init_data["obstacles_pos"]
    vel = init_data["obstacles_vel"]
    rad = init_data["obstacles_r"]
    path_a = init_data["obstacles_path_a"]
    path_b = init_data["obstacles_path_b"]
    obstacles: List[ObstacleState] = []
    for i in range(len(rad)):
        obstacles.append(
            ObstacleState(
                pos=np.array(pos[i], dtype=np.float32),
                vel=np.array(vel[i], dtype=np.float32),
                radius=float(rad[i]),
                path_a=np.array(path_a[i], dtype=np.float32),
                path_b=np.array(path_b[i], dtype=np.float32),
            )
        )
    return obstacles


def step_obstacles(obstacles: List[ObstacleState], dt: float) -> None:
    for ob in obstacles:
        prev_pos = ob.pos.copy()
        ob.pos += ob.vel * dt
        ab = ob.path_b - ob.path_a
        if np.linalg.norm(ab) > 1e-6:
            t = np.dot(ob.pos - ob.path_a, ab) / np.dot(ab, ab)
            if t <= 0.0 or t >= 1.0:
                ob.vel *= -1
                ob.pos = prev_pos


def reflect_position(p0: float, v: float, length: float, t: float) -> float:
    if length < 1e-6:
        return 0.0
    cycle = 2.0 * length
    s = (p0 + v * t) % cycle
    if s <= length:
        return s
    return cycle - s


def predict_obstacle_position(ob: ObstacleState, t: float) -> np.ndarray:
    direction = ob.path_b - ob.path_a
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return ob.pos.copy()
    dir_unit = direction / length
    s0 = float(np.dot(ob.pos - ob.path_a, dir_unit))
    v0 = float(np.dot(ob.vel, dir_unit))
    s = reflect_position(s0, v0, length, t)
    return ob.path_a + dir_unit * s


def predict_obstacles(
    obstacles: List[ObstacleState], dt: float, horizon: int
) -> np.ndarray:
    obs_traj = np.zeros((horizon, len(obstacles), 2), dtype=np.float32)
    for k in range(horizon):
        t = (k + 1) * dt
        for i, ob in enumerate(obstacles):
            obs_traj[k, i] = predict_obstacle_position(ob, t)
    return obs_traj


def find_start_goal(
    base_map: np.ndarray, fallback_goal: Tuple[int, int]
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    ys, xs = np.nonzero(base_map == 208)
    if len(xs) == 0:
        raise RuntimeError("Start cell (value 208) not found in map.")
    start = (int(xs[0]), int(ys[0]))

    ys, xs = np.nonzero(base_map == 209)
    if len(xs) == 0:
        goal = (int(fallback_goal[0]), int(fallback_goal[1]))
    else:
        goal = (int(xs[0]), int(ys[0]))
    return start, goal


def main() -> None:
    parser = argparse.ArgumentParser(description="Module C: main loop + visualization")
    parser.add_argument("map_png", type=str, help="path to grayscale map")
    parser.add_argument("init_config", type=str, help="path to dynamic_init_*.pkl.lz4")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--inflate", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=18)
    parser.add_argument("--lookahead", type=int, default=20)
    parser.add_argument("--robot-radius", type=float, default=4.0)
    parser.add_argument("--margin", type=float, default=2.0)
    parser.add_argument("--speed-limit", type=float, default=8.0)
    args = parser.parse_args()

    init_data = load_compressed(args.init_config)
    fallback_goal = init_data.get("goal_cell")
    if fallback_goal is None:
        raise RuntimeError("goal_cell not found in init config.")

    base_map = load_base_map(args.map_png)
    start, goal = find_start_goal(base_map, fallback_goal=fallback_goal)

    wall_mask = ~free_mask(base_map)
    inflated = inflate_obstacles(wall_mask, radius=int(args.inflate))
    inflated_grid = base_map.copy()
    inflated_grid[inflated] = 0
    global_path = astar(inflated_grid, start, goal)

    obstacles = build_obstacles(init_data)
    obs_r = init_data["obstacles_r"]

    robot_pos = np.array(start, dtype=np.float32)
    history_robot: List[np.ndarray] = []
    history_obs: List[np.ndarray] = []

    for _ in range(args.frames):
        step_obstacles(obstacles, dt=args.dt)
        obs_traj = predict_obstacles(obstacles, dt=args.dt, horizon=args.horizon)
        target = choose_lookahead(global_path, robot_pos, args.lookahead)

        bounds = (0.0, float(base_map.shape[1] - 1), 0.0, float(base_map.shape[0] - 1))
        v_seq, ok = solve_mpc(
            start=robot_pos,
            target=target,
            obs_traj=obs_traj,
            obs_r=obs_r,
            bounds=bounds,
            dt=args.dt,
            horizon=args.horizon,
            r_robot=args.robot_radius,
            margin=args.margin,
        )

        if not ok:
            v_cmd = np.zeros(2, dtype=np.float32)
        else:
            v_cmd = v_seq[0]
            speed = float(np.linalg.norm(v_cmd))
            if speed > args.speed_limit:
                v_cmd = v_cmd / (speed + 1e-6) * args.speed_limit

        robot_pos = robot_pos + v_cmd * args.dt

        history_robot.append(robot_pos.copy())
        history_obs.append(np.array([ob.pos for ob in obstacles], dtype=np.float32))

    fig, ax = plt.subplots()
    ax.imshow(base_map, cmap="gray", vmin=0, vmax=255)
    ax.set_title("Dynamic Obstacle Avoidance")

    path_arr = np.array(global_path, dtype=np.float32)
    ax.plot(path_arr[:, 0], path_arr[:, 1], "r-", lw=1.0, label="A* path")

    robot_scatter = ax.scatter([], [], c="blue", s=40, label="robot")
    (robot_traj_line,) = ax.plot([], [], "b-", lw=1.2, label="MPC traj")

    obstacle_patches: List[Circle] = []
    for ob in obstacles:
        circle = Circle(
            (ob.pos[0], ob.pos[1]),
            ob.radius,
            edgecolor="orange",
            facecolor="none",
            lw=1.2,
        )
        ax.add_patch(circle)
        obstacle_patches.append(circle)

    ax.legend(loc="upper right")

    def update(frame_idx: int):
        robot_pos_t = history_robot[frame_idx]
        obs_pos_t = history_obs[frame_idx]

        robot_scatter.set_offsets([robot_pos_t])
        traj = np.array(history_robot[: frame_idx + 1])
        robot_traj_line.set_data(traj[:, 0], traj[:, 1])

        for i, circle in enumerate(obstacle_patches):
            circle.center = (float(obs_pos_t[i, 0]), float(obs_pos_t[i, 1]))

        return [robot_scatter, robot_traj_line, *obstacle_patches]

    _ = FuncAnimation(fig, update, frames=len(history_robot), interval=50, blit=True)
    plt.show()


if __name__ == "__main__":
    main()
