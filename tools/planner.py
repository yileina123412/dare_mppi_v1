#!/usr/bin/env python3
import argparse
import gzip
import math
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

from dynamic_gen_2 import DynamicWorld


def load_base_map(png_path):
    from PIL import Image

    return np.array(Image.open(png_path).convert("L"), dtype=np.uint8)


def load_dynamic_dataset(path):
    with open(path, "rb") as f:
        magic = f.read(4)

    if magic.startswith(b"\x04\x22\x4d\x18"):
        import importlib

        lz4_frame = importlib.import_module("lz4.frame")
        with lz4_frame.open(path, "rb") as f:
            return pickle.loads(f.read())

    if magic.startswith(b"\x1f\x8b"):
        with gzip.open(path, "rb") as f:
            return pickle.load(f)

    try:
        import importlib

        lz4_frame = importlib.import_module("lz4.frame")
        with lz4_frame.open(path, "rb") as f:
            return pickle.loads(f.read())
    except Exception:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)


def free_mask_from_map(base_map):
    return (base_map > 150) | ((base_map <= 80) & (base_map >= 50))


def inflate_obstacles(occ, radius):
    if radius <= 0:
        return occ.copy()
    from scipy import ndimage

    r = int(radius)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    selem = (xx * xx + yy * yy) <= r * r
    inflated = ndimage.binary_dilation(occ.astype(bool), structure=selem)
    return inflated.astype(np.uint8)


def astar(grid, start, goal, use_euclid=True):
    h, w = grid.shape

    def in_bounds(p):
        x, y = p
        return 0 <= x < w and 0 <= y < h

    def passable(p):
        x, y = p
        return grid[y, x] == 0

    def heuristic(a, b):
        if use_euclid:
            return math.hypot(a[0] - b[0], a[1] - b[1])
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    import heapq

    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    gscore = {start: 0.0}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            # reconstruct
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        for dx, dy in neighbors:
            nxt = (current[0] + dx, current[1] + dy)
            if not in_bounds(nxt) or not passable(nxt):
                continue
            step = math.hypot(dx, dy)
            ng = gscore[current] + step
            if nxt not in gscore or ng < gscore[nxt]:
                gscore[nxt] = ng
                f = ng + heuristic(nxt, goal)
                came_from[nxt] = current
                heapq.heappush(open_set, (f, nxt))

    return None


def select_subgoal(path, robot_xy, window_radius=10.0):
    if not path:
        return robot_xy

    path_arr = np.array(path, dtype=np.float32)
    rx, ry = robot_xy
    dists = np.linalg.norm(path_arr - np.array([rx, ry], dtype=np.float32), axis=1)
    closest_idx = int(np.argmin(dists))

    # 找到路径上在窗口内最远的点
    in_window = np.where(dists <= window_radius)[0]
    in_window = in_window[in_window >= closest_idx]
    if len(in_window) > 0:
        return tuple(path_arr[int(in_window[-1])])

    # 若窗口外，沿路径向前推进 window_radius
    total = 0.0
    for i in range(closest_idx, len(path_arr) - 1):
        seg = np.linalg.norm(path_arr[i + 1] - path_arr[i])
        total += seg
        if total >= window_radius:
            return tuple(path_arr[i + 1])

    return tuple(path_arr[-1])


class MPCPlanner:
    def __init__(self, dt=0.1, T_p=8, v_max=1.0, r_robot=1.0, margin=0.5):
        import casadi as ca

        self.ca = ca
        self.dt = dt
        self.Tp = T_p
        self.v_max = v_max
        self.r_robot = r_robot
        self.margin = margin

    def plan(self, x0, subgoal, obstacles):
        ca = self.ca
        T = self.Tp
        dt = self.dt

        # decision variables: velocities vx, vy
        vx = ca.MX.sym("vx", T)
        vy = ca.MX.sym("vy", T)

        # state rollout
        x = ca.MX.sym("x0", 2)
        x_next = x
        for k in range(T):
            x_next = x_next + ca.vertcat(vx[k], vy[k]) * dt

        # cost
        cost = ca.sumsqr(x_next - subgoal)
        for k in range(1, T):
            cost += 0.1 * ca.sumsqr(ca.vertcat(vx[k] - vx[k - 1], vy[k] - vy[k - 1]))

        # constraints
        g = []
        lbg = []
        ubg = []

        # velocity bounds
        for k in range(T):
            g.append(vx[k])
            lbg.append(-self.v_max)
            ubg.append(self.v_max)
            g.append(vy[k])
            lbg.append(-self.v_max)
            ubg.append(self.v_max)

        # collision constraints
        xk = ca.MX.sym("xk", 2)
        xk = x
        for k in range(1, T + 1):
            xk = xk + ca.vertcat(vx[k - 1], vy[k - 1]) * dt
            for px, py, vx_o, vy_o, r_o in obstacles:
                ox = px + vx_o * dt * k
                oy = py + vy_o * dt * k
                dist2 = (xk[0] - ox) ** 2 + (xk[1] - oy) ** 2
                min_dist = self.r_robot + r_o + self.margin
                g.append(dist2)
                lbg.append(min_dist**2)
                ubg.append(1e9)

        nlp = {"x": ca.vertcat(vx, vy), "f": cost, "g": ca.vertcat(*g), "p": x}
        solver = ca.nlpsol(
            "solver", "ipopt", nlp, {"ipopt.print_level": 0, "print_time": 0}
        )

        try:
            sol = solver(x0=np.zeros(2 * T), lbg=lbg, ubg=ubg, p=np.array(x0))
            sol_x = np.array(sol["x"]).reshape(-1)
            vx_sol = sol_x[:T]
            vy_sol = sol_x[T:]
            return np.array([vx_sol[0], vy_sol[0]], dtype=np.float32), True
        except Exception:
            return np.array([0.0, 0.0], dtype=np.float32), False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("map_png", type=str)
    parser.add_argument("--dynamic-pkl", type=str, default=None)
    parser.add_argument("--start-x", type=int, default=None)
    parser.add_argument("--start-y", type=int, default=None)
    parser.add_argument("--goal-x", type=int, default=None)
    parser.add_argument("--goal-y", type=int, default=None)
    parser.add_argument("--inflate", type=int, default=10)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--window-radius", type=float, default=30.0)
    parser.add_argument("--v-max", type=float, default=10.0)
    parser.add_argument("--r-robot", type=float, default=1.0)
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--no-anim", action="store_true")
    args = parser.parse_args()

    base_map = load_base_map(args.map_png)
    free = free_mask_from_map(base_map)

    # 读取起点/终点（可手动指定）
    ys, xs = np.nonzero(base_map == 208)
    if args.start_x is None and len(xs) > 0:
        start = (int(xs[0]), int(ys[0]))
    else:
        start = (int(args.start_x), int(args.start_y))

    goal = None

    # 优先从动态数据集中读取终点
    if args.dynamic_pkl is not None:
        data = load_dynamic_dataset(args.dynamic_pkl)
        header = data.get("header", {})
        if header.get("goal_cell") is not None:
            gx, gy = header["goal_cell"]
            goal = (int(gx), int(gy))

    # 若命令行指定，覆盖
    if args.goal_x is not None and args.goal_y is not None:
        goal = (int(args.goal_x), int(args.goal_y))

    # 回退：取远离起点的自由点
    if goal is None:
        free_cells = np.argwhere(free)
        d = np.sum((free_cells[:, ::-1] - np.array(start)) ** 2, axis=1)
        idx = np.argmax(d)
        gy, gx = free_cells[idx]
        goal = (int(gx), int(gy))

    occ = (~free).astype(np.uint8)
    inflated = inflate_obstacles(occ, args.inflate)

    path = astar(inflated, start, goal, use_euclid=True)
    if path is None:
        print("A* failed.")
        return

    # 可视化全局路径
    img = base_map.copy()
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    px = [p[0] for p in path]
    py = [p[1] for p in path]
    plt.plot(px, py, "r-", linewidth=1.5)
    plt.scatter([start[0]], [start[1]], c="cyan", s=80, label="start")
    plt.scatter([goal[0]], [goal[1]], c="lime", s=80, marker="x", label="goal")
    plt.title("Global A* Path")
    plt.legend()
    plt.show()

    if args.dynamic_pkl is None:
        return

    data = load_dynamic_dataset(args.dynamic_pkl)
    frames = data.get("frames", [])
    header = data.get("header", {})
    sim_init = header.get("sim_init", None)
    steps = int(args.steps) if args.steps is not None else max(200, len(frames))

    world = None
    if sim_init is not None:
        world = DynamicWorld(base_map=base_map, dt=sim_init.get("dt", 0.1))
        world.set_obstacles(
            sim_init["obstacles_pos"],
            sim_init["obstacles_vel"],
            sim_init["obstacles_r"],
        )
        if "obstacles_path_a" in sim_init and "obstacles_path_b" in sim_init:
            world.set_routes(sim_init["obstacles_path_a"], sim_init["obstacles_path_b"])
        world.set_goal_cell(sim_init.get("goal_cell"))

    planner = MPCPlanner(
        dt=0.1, T_p=8, v_max=args.v_max, r_robot=args.r_robot, margin=args.margin
    )

    robot = np.array(start, dtype=np.float32)
    traj = [robot.copy()]
    free = free_mask_from_map(base_map)

    # 【修改点 1】：新增 obs_history 用于录制每一帧的障碍物状态
    obs_history = []

    for t in range(steps):
        if world is not None:
            pos, vel, rad = world.get_obstacle_state()
            obstacles = [
                (pos[i, 0], pos[i, 1], vel[i, 0], vel[i, 1], rad[i])
                for i in range(len(pos))
            ]
        else:
            frame = frames[t % len(frames)]
            pos = frame["obstacles_pos"]
            vel = frame["obstacles_vel"]
            rad = frame["obstacles_r"]
            obstacles = [
                (pos[i, 0], pos[i, 1], vel[i, 0], vel[i, 1], rad[i])
                for i in range(len(pos))
            ]

        # 把当前真实状态录进磁带
        obs_history.append(obstacles)

        subgoal = select_subgoal(path, robot, window_radius=args.window_radius)
        v_cmd, ok = planner.plan(robot, np.array(subgoal, dtype=np.float32), obstacles)
        if not ok:
            v_cmd = np.array([0.0, 0.0], dtype=np.float32)

        next_pos = robot + v_cmd * 0.1
        nx, ny = int(round(next_pos[0])), int(round(next_pos[1]))
        if (
            not (0 <= nx < base_map.shape[1] and 0 <= ny < base_map.shape[0])
            or not free[ny, nx]
        ):
            v_cmd = np.array([0.0, 0.0], dtype=np.float32)
            next_pos = robot

        robot = next_pos
        traj.append(robot.copy())

        if world is not None:
            world.step()

    # 可视化局部规划轨迹（静态）
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.plot(px, py, "r-", linewidth=1.0, alpha=0.7, label="global path")
    tr = np.array(traj)
    plt.plot(tr[:, 0], tr[:, 1], "b-", linewidth=2.0, label="mpc traj")
    plt.scatter([start[0]], [start[1]], c="cyan", s=80, label="start")
    plt.scatter([goal[0]], [goal[1]], c="lime", s=80, marker="x", label="goal")
    plt.title("Local MPC Trajectory")
    plt.legend()
    plt.show()

    if args.no_anim:
        return

    # 动态动画：机器人 + 动态障碍物
    fig, ax = plt.subplots()
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.plot(px, py, "r-", linewidth=1.0, alpha=0.5, label="global path")
    robot_artist = ax.scatter(
        [tr[0, 0]], [tr[0, 1]], c="dodgerblue", s=60, label="robot"
    )
    ax.scatter([start[0]], [start[1]], c="cyan", s=80, label="start")
    ax.scatter([goal[0]], [goal[1]], c="lime", s=80, marker="x", label="goal")

    # 【修改点 2】：直接从我们刚刚录制的历史数据中取出第一帧初始化圆
    first_frame_obs = obs_history[0]
    obs_circles = []
    for obs in first_frame_obs:
        px_o, py_o, _, _, r_o = obs
        c = Circle((px_o, py_o), r_o, color="orange", alpha=0.5)
        ax.add_patch(c)
        obs_circles.append(c)

    ax.set_title("MPC with Dynamic Obstacles")
    ax.legend(loc="upper right")

    def update(t):
        # 【修改点 3】：不再调用 world.step()，而是直接从 history 中拿那一帧的数据
        idx = min(t, len(obs_history) - 1)
        current_obs = obs_history[idx]

        for i, c in enumerate(obs_circles):
            px_o, py_o, _, _, r_o = current_obs[i]
            c.center = (px_o, py_o)
            c.set_radius(r_o)

        t_idx = min(t, len(tr) - 1)
        robot_artist.set_offsets([tr[t_idx, 0], tr[t_idx, 1]])
        return [robot_artist] + obs_circles

    _ = FuncAnimation(fig, update, frames=steps, interval=50, blit=True, repeat=True)
    plt.show()


if __name__ == "__main__":
    main()
