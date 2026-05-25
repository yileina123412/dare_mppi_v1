#!/usr/bin/env python3
import argparse
import gzip
import os
import pickle
from typing import Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# =========================
# 1) 物理引擎层 (The State) - 重构版：确定性巡逻模式
# =========================
class DynamicWorld:
    def __init__(
        self,
        base_map: np.ndarray,
        dt: float = 0.1,
        num_obstacles: int = 5,
        radius_range: Tuple[float, float] = (3.0, 7.0),
        speed_range: Tuple[float, float] = (4.0, 12.0),
        spawn_grid_n: int = 5,
        start_avoid_radius: float = 10.0,
        goal_avoid_radius: float = 10.0,
        goal_value: int = 209,
        seed: int = 0,
    ):
        if base_map.ndim != 2:
            raise ValueError(f"Expected 2D base map, got {base_map.shape}")

        self.base_map = base_map.astype(np.uint8)
        self.height, self.width = base_map.shape
        self.dt = float(dt)
        self.rng = np.random.default_rng(int(seed))
        self.spawn_grid_n = int(spawn_grid_n)
        self.start_avoid_radius = float(start_avoid_radius)
        self.goal_avoid_radius = float(goal_avoid_radius)
        self.goal_value = int(goal_value)

        self.free_mask = self._free_mask()
        self.start_cells = self._find_start_cells(self.base_map)
        self.goal_cell = self._sample_goal_cell()

        # 动态障碍物列表（固定路线）
        self.obstacles = self._spawn_patrol_obstacles(
            num_obstacles, radius_range, speed_range, self.spawn_grid_n
        )

    def _free_mask(self):
        return (self.base_map > 150) | ((self.base_map <= 80) & (self.base_map >= 50))

    def _find_start_cells(self, base_map: np.ndarray):
        ys, xs = np.nonzero(base_map == 208)
        return list(zip(xs.tolist(), ys.tolist()))

    def _sample_goal_cell(self):
        free_cells = np.argwhere(self.free_mask)
        if len(free_cells) == 0:
            return None

        if self.start_cells:
            start = np.array(self.start_cells[0], dtype=np.float32)
            dists = np.sum((free_cells[:, ::-1] - start) ** 2, axis=1)
            k = max(1, int(0.1 * len(dists)))
            idx = np.argpartition(dists, -k)[-k:]
            pick = int(self.rng.integers(0, len(idx)))
            cy, cx = free_cells[idx[pick]]
            return (int(cx), int(cy))

        cy, cx = free_cells[self.rng.integers(0, len(free_cells))]
        return (int(cx), int(cy))

    def _circle_is_free(self, cx, cy, r, free_mask):
        # 边界检查
        if (
            cx - r < 1
            or cx + r > self.width - 2
            or cy - r < 1
            or cy + r > self.height - 2
        ):
            return False
        yy, xx = np.ogrid[: self.height, : self.width]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
        return bool(np.all(free_mask[mask]))

    def _find_patrol_endpoints(self, cx, cy, r, angle):
        """沿给定角度前后发射射线，找到不撞墙的最远两个端点"""
        dx = np.cos(angle)
        dy = np.sin(angle)
        step_size = 2.0  # 步长越小越精确，但计算稍慢

        # 向前探测 (端点A)
        fx, fy = cx, cy
        while self._circle_is_free(
            fx + dx * step_size, fy + dy * step_size, r, self.free_mask
        ):
            fx += dx * step_size
            fy += dy * step_size

        # 向后探测 (端点B)
        bx, by = cx, cy
        while self._circle_is_free(
            bx - dx * step_size, by - dy * step_size, r, self.free_mask
        ):
            bx -= dx * step_size
            by -= dy * step_size

        return np.array([fx, fy]), np.array([bx, by])

    def _spawn_patrol_obstacles(self, num_obstacles, radius_range, speed_range, grid_n):
        obstacles = []
        r_min, r_max = radius_range
        v_min, v_max = speed_range

        free_cells = np.argwhere(self.free_mask)
        if len(free_cells) == 0:
            raise RuntimeError("No free cells in base map.")

        grid_n = max(1, int(grid_n))
        cell_w = self.width / grid_n
        cell_h = self.height / grid_n

        grid_cells = [(gy, gx) for gy in range(grid_n) for gx in range(grid_n)]
        self.rng.shuffle(grid_cells)

        def _cells_for_pass():
            return list(grid_cells)

        tries = 0
        pass_cells = _cells_for_pass()

        while len(obstacles) < num_obstacles and tries < num_obstacles * 500:
            tries += 1
            if not pass_cells:
                pass_cells = _cells_for_pass()

            gy, gx = pass_cells.pop()
            x0, x1 = int(gx * cell_w), int(min((gx + 1) * cell_w, self.width))
            y0, y1 = int(gy * cell_h), int(min((gy + 1) * cell_h, self.height))

            cell_free = self.free_mask[y0:y1, x0:x1]
            if not np.any(cell_free):
                continue

            ys, xs = np.nonzero(cell_free)
            pick = self.rng.integers(0, len(xs))
            cy = float(y0 + ys[pick])
            cx = float(x0 + xs[pick])
            r = float(self.rng.uniform(r_min, r_max))

            if not self._circle_is_free(cx, cy, r, self.free_mask):
                continue

            # 起点避让检查
            if self.start_cells:
                min_dist = r + self.start_avoid_radius
                too_close = False
                for sx, sy in self.start_cells:
                    if (cx - sx) ** 2 + (cy - sy) ** 2 < min_dist**2:
                        too_close = True
                        break
                if too_close:
                    continue

            # 固定路线：为每个障碍物选一条线段在自由空间往返
            speed = float(self.rng.uniform(v_min, v_max))
            p0 = np.array([float(cx), float(cy)], dtype=np.float32)
            p1 = self._sample_free_point(self.free_mask, r)
            if p1 is None:
                continue
            direction = p1 - p0
            norm = float(np.linalg.norm(direction))
            if norm < 1e-6:
                continue
            vel = (direction / norm) * speed

            new_ob = {
                "pos": p0,
                "vel": vel,
                "radius": r,
                "path_a": p0,
                "path_b": p1,
            }
            obstacles.append(new_ob)

        return obstacles

    def _sample_free_point(self, free_mask, r):
        free_cells = np.argwhere(free_mask)
        if len(free_cells) == 0:
            return None
        for _ in range(200):
            cy, cx = free_cells[self.rng.integers(0, len(free_cells))]
            if self._circle_is_free(float(cx), float(cy), r, free_mask):
                return np.array([float(cx), float(cy)], dtype=np.float32)
        return None

    def step(self):
        # 障碍物沿固定路线匀速往返
        for ob in self.obstacles:
            prev_pos = ob["pos"].copy()
            ob["pos"] += ob["vel"] * self.dt

            if "path_a" in ob and "path_b" in ob:
                a = ob["path_a"]
                b = ob["path_b"]
                ab = b - a
                if np.linalg.norm(ab) > 1e-6:
                    t = np.dot(ob["pos"] - a, ab) / np.dot(ab, ab)
                    if t <= 0.0 or t >= 1.0:
                        ob["vel"] *= -1
                        ob["pos"] = prev_pos

    def set_obstacles(
        self, positions: np.ndarray, velocities: np.ndarray, radii: np.ndarray
    ):
        self.obstacles = []
        for i in range(len(positions)):
            pos = np.array(positions[i], dtype=np.float32)
            vel = np.array(velocities[i], dtype=np.float32)
            self.obstacles.append(
                {
                    "pos": pos,
                    "vel": vel,
                    "radius": float(radii[i]),
                    "path_a": pos,
                    "path_b": pos + (vel / (np.linalg.norm(vel) + 1e-6)) * 50.0,
                }
            )

    def set_routes(self, path_a: np.ndarray, path_b: np.ndarray):
        for i in range(min(len(self.obstacles), len(path_a), len(path_b))):
            self.obstacles[i]["path_a"] = np.array(path_a[i], dtype=np.float32)
            self.obstacles[i]["path_b"] = np.array(path_b[i], dtype=np.float32)

    def set_goal_cell(self, goal_cell: Optional[Tuple[int, int]]):
        self.goal_cell = goal_cell

    def get_obstacle_state(self):
        positions = np.array([ob["pos"] for ob in self.obstacles], dtype=np.float32)
        velocities = np.array([ob["vel"] for ob in self.obstacles], dtype=np.float32)
        radii = np.array([ob["radius"] for ob in self.obstacles], dtype=np.float32)
        return positions, velocities, radii


# =================================
# 2) 网格渲染层 (Occupancy Grid)
# =================================
class OccupancyRenderer:
    def __init__(self, world: DynamicWorld):
        self.world = world

    def render(self):
        # grid 直接使用 base_map 作为底图，保证格式尽量与 maps_train 一致
        grid = self.world.base_map.copy()

        # 标记终点
        if self.world.goal_cell is not None:
            gx, gy = self.world.goal_cell
            if 0 <= gx < self.world.width and 0 <= gy < self.world.height:
                grid[gy, gx] = self.world.goal_value

        # 动态障碍物绘制为 127（障碍）
        vx_map = np.zeros_like(grid, dtype=np.float32)
        vy_map = np.zeros_like(grid, dtype=np.float32)

        yy, xx = np.indices(grid.shape)
        for ob in self.world.obstacles:
            cx, cy = ob["pos"]
            r = ob["radius"]

            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
            grid[mask] = 127
            vx_map[mask] = ob["vel"][0]
            vy_map[mask] = ob["vel"][1]

        return grid, vx_map, vy_map

    def sample_free_nodes(self, grid: np.ndarray, m: int = 200, min_dist: float = 6.0):
        """在自由空间采样 m 个节点 (Poisson-like 简化版)."""
        free_mask = (grid > 150) | ((grid <= 80) & (grid >= 50))
        free_cells = np.argwhere(free_mask)  # (y,x)
        if len(free_cells) == 0:
            return np.zeros((0, 2), dtype=np.float32)

        rng = np.random.default_rng(0)
        rng.shuffle(free_cells)

        selected = []
        for y, x in free_cells:
            if len(selected) >= m:
                break
            if all(
                (x - sx) ** 2 + (y - sy) ** 2 >= min_dist**2 for (sx, sy) in selected
            ):
                selected.append((x, y))

        return np.array(selected, dtype=np.float32)


# =================================
# 3) 数据封装层 (Dataset Collector)
# =================================
class DatasetCollector:
    def __init__(self):
        self.buffer = []

    def collect(self, obstacles_pos, obstacles_vel, obstacles_r, nodes, expert_action):
        sample = {
            "obstacles_pos": obstacles_pos.copy(),
            "obstacles_vel": obstacles_vel.copy(),
            "obstacles_r": obstacles_r.copy(),
            "nodes": nodes.copy(),
            "expert_action": expert_action.copy(),
        }
        self.buffer.append(sample)

    def fake_expert_action(self, horizon=8):
        # 占位的 MPC 输出 (8步)
        return np.zeros((horizon, 2), dtype=np.float32)


def load_base_map(png_path: str) -> np.ndarray:
    from PIL import Image

    img = Image.open(png_path).convert("L")
    return np.array(img, dtype=np.uint8)


def dump_compressed(data, out_path: str, compress: str = "lz4"):
    compress = compress.lower()
    if compress == "lz4":
        try:
            import importlib

            lz4_frame = importlib.import_module("lz4.frame")
            with lz4_frame.open(out_path, mode="wb") as f:
                f.write(pickle.dumps(data))
            return
        except Exception:
            # 回退到 gzip
            pass

    with gzip.open(out_path, "wb") as f:
        pickle.dump(data, f)


def save_dataset(
    out_path: str,
    base_map: np.ndarray,
    base_map_path: str,
    goal_cell: Optional[Tuple[int, int]],
    goal_value: int,
    sim_init: dict,
    frames: list,
    compress: str,
    embed_base_map: bool,
):
    header = {
        "base_map_path": base_map_path,
        "base_map": base_map if embed_base_map else None,
        "format": "dynamic_obstacles_v1",
        "goal_cell": goal_cell,
        "goal_value": int(goal_value),
        "sim_init": sim_init,
    }
    payload = {"header": header, "frames": frames}
    dump_compressed(payload, out_path, compress=compress)


# =========================
# 可视化与主循环
# =========================
def main():
    parser = argparse.ArgumentParser(description="Dynamic obstacles on DARE maps")
    parser.add_argument(
        "map_png", type=str, nargs="?", default=None, help="path to maps_train/1.png"
    )
    parser.add_argument(
        "--maps-dir", type=str, default=None, help="maps folder for batch mode"
    )
    parser.add_argument(
        "--map-start", type=int, default=None, help="start index (e.g., 1)"
    )
    parser.add_argument(
        "--map-end", type=int, default=None, help="end index inclusive (e.g., 100)"
    )
    parser.add_argument("--out-dir", type=str, default="dynamic_map")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--num-obstacles", type=int, default=25)
    parser.add_argument("--radius-min", type=float, default=7.0)
    parser.add_argument("--radius-max", type=float, default=10.0)
    parser.add_argument("--speed-min", type=float, default=10.0)
    parser.add_argument("--speed-max", type=float, default=12.0)
    parser.add_argument("--spawn-grid", type=int, default=5)
    parser.add_argument("--start-avoid-radius", type=float, default=10.0)
    parser.add_argument("--goal-avoid-radius", type=float, default=10.0)
    parser.add_argument("--goal-value", type=int, default=209)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-m", type=int, default=200)
    parser.add_argument("--sample-min-dist", type=float, default=6.0)
    parser.add_argument(
        "--compress", type=str, default="lz4", choices=["lz4", "pickle"]
    )
    parser.add_argument("--embed-base-map", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    if args.map_png is None and (
        args.maps_dir is None or args.map_start is None or args.map_end is None
    ):
        raise SystemExit("Provide map_png or --maps-dir with --map-start/--map-end.")

    if args.map_png is not None:
        map_list = [args.map_png]
    else:
        maps_dir = os.path.expanduser(args.maps_dir)
        map_list = [
            os.path.join(maps_dir, f"{i}.png")
            for i in range(int(args.map_start), int(args.map_end) + 1)
        ]

    os.makedirs(args.out_dir, exist_ok=True)
    show_gui = (not args.no_gui) and (len(map_list) == 1)

    for map_path in map_list:
        if not os.path.exists(map_path):
            print(f"Skip missing map: {map_path}")
            continue

        base_map = load_base_map(map_path)
        world = DynamicWorld(
            base_map=base_map,
            dt=args.dt,
            num_obstacles=args.num_obstacles,
            radius_range=(args.radius_min, args.radius_max),
            speed_range=(args.speed_min, args.speed_max),
            spawn_grid_n=args.spawn_grid,
            start_avoid_radius=args.start_avoid_radius,
            goal_avoid_radius=args.goal_avoid_radius,
            goal_value=args.goal_value,
            seed=args.seed,
        )
        renderer = OccupancyRenderer(world)
        collector = DatasetCollector()

        init_pos, init_vel, init_r = world.get_obstacle_state()
        init_path_a = np.array(
            [ob["path_a"] for ob in world.obstacles], dtype=np.float32
        )
        init_path_b = np.array(
            [ob["path_b"] for ob in world.obstacles], dtype=np.float32
        )
        sim_init = {
            "dt": float(args.dt),
            "seed": int(args.seed),
            "start_cells": world.start_cells,
            "goal_cell": world.goal_cell,
            "goal_value": world.goal_value,
            "obstacles_pos": init_pos,
            "obstacles_vel": init_vel,
            "obstacles_r": init_r,
            "obstacles_path_a": init_path_a,
            "obstacles_path_b": init_path_b,
        }

        if show_gui:
            fig, ax = plt.subplots()
            grid, _, _ = renderer.render()
            im = ax.imshow(grid, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"Dynamic obstacles on {os.path.basename(map_path)}")

            # 可视化标记起点/终点（避免灰度近似看不见）
            start_artist = None
            goal_artist = None
            if world.start_cells:
                sx, sy = world.start_cells[0]
                start_artist = ax.scatter(
                    [sx],
                    [sy],
                    c="cyan",
                    s=120,
                    marker="o",
                    edgecolors="black",
                    linewidths=1.0,
                    label="start",
                    zorder=3,
                )
            if world.goal_cell is not None:
                gx, gy = world.goal_cell
                goal_artist = ax.scatter(
                    [gx],
                    [gy],
                    c="lime",
                    s=160,
                    marker="X",
                    edgecolors="black",
                    linewidths=1.0,
                    label="goal",
                    zorder=3,
                )
            if start_artist is not None or goal_artist is not None:
                ax.legend(loc="upper right")

            def update(frame):
                world.step()
                grid_t, _, _ = renderer.render()
                nodes = renderer.sample_free_nodes(
                    grid_t, m=args.sample_m, min_dist=args.sample_min_dist
                )

                obstacles_pos, obstacles_vel, obstacles_r = world.get_obstacle_state()
                expert_action = collector.fake_expert_action()
                collector.collect(
                    obstacles_pos, obstacles_vel, obstacles_r, nodes, expert_action
                )

                im.set_data(grid_t)
                artists = [im]
                if start_artist is not None:
                    artists.append(start_artist)
                if goal_artist is not None:
                    artists.append(goal_artist)
                return artists

            _ = FuncAnimation(fig, update, frames=args.frames, interval=50, blit=True)
            plt.show()
        else:
            for _ in range(args.frames):
                world.step()
                grid_t, _, _ = renderer.render()
                nodes = renderer.sample_free_nodes(
                    grid_t, m=args.sample_m, min_dist=args.sample_min_dist
                )
                obstacles_pos, obstacles_vel, obstacles_r = world.get_obstacle_state()
                expert_action = collector.fake_expert_action()
                collector.collect(
                    obstacles_pos, obstacles_vel, obstacles_r, nodes, expert_action
                )

        base_name = os.path.splitext(os.path.basename(map_path))[0]
        parent_name = os.path.basename(os.path.dirname(map_path))
        tag = f"{parent_name}_{base_name}" if parent_name else base_name
        out_path = os.path.join(
            args.out_dir,
            f"dynamic_{tag}.pkl.lz4"
            if args.compress == "lz4"
            else f"dynamic_{tag}.pkl.gz",
        )
        save_dataset(
            out_path,
            base_map=base_map,
            base_map_path=map_path,
            goal_cell=world.goal_cell,
            goal_value=world.goal_value,
            sim_init=sim_init,
            frames=collector.buffer,
            compress=args.compress,
            embed_base_map=args.embed_base_map,
        )

        print(f"Collected samples: {len(collector.buffer)}")
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
