#!/usr/bin/env python3
import argparse
import gzip
import os
import pickle
from typing import List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# =========================
# 1) 物理引擎层 (The State)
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

        # 静态墙壁：从 base_map 中解析 (非自由像素均视作障碍)
        self.free_mask = self._free_mask()
        self.walls = self._extract_walls(self.base_map)
        self.start_cells = self._find_start_cells(self.base_map)
        self.goal_cell = self._sample_goal_cell()

        # 动态障碍物列表
        self.obstacles = self._spawn_obstacles(
            num_obstacles, radius_range, speed_range, self.spawn_grid_n
        )

    def _extract_walls(self, base_map: np.ndarray):
        # 兼容 maps_train 语义：>150 为自由，50~80 为自由，其余视作障碍
        free_mask = (base_map > 150) | ((base_map <= 80) & (base_map >= 50))
        wall_mask = ~free_mask
        ys, xs = np.nonzero(wall_mask)
        return set(zip(xs.tolist(), ys.tolist()))

    def _spawn_obstacles(self, num_obstacles, radius_range, speed_range, grid_n):
        obstacles = []
        r_min, r_max = radius_range
        v_min, v_max = speed_range

        # 在自由区域随机放置障碍物中心
        free_mask = self.free_mask
        free_cells = np.argwhere(free_mask)
        if len(free_cells) == 0:
            raise RuntimeError("No free cells in base map.")

        grid_n = max(1, int(grid_n))
        cell_w = self.width / grid_n
        cell_h = self.height / grid_n

        # 构建网格单元索引
        grid_cells = [(gy, gx) for gy in range(grid_n) for gx in range(grid_n)]
        self.rng.shuffle(grid_cells)

        def _cells_for_pass():
            # 避免障碍物过分聚集：每个网格尽量最多放一个
            return list(grid_cells)

        tries = 0
        pass_cells = _cells_for_pass()
        while len(obstacles) < num_obstacles and tries < num_obstacles * 500:
            tries += 1
            if not pass_cells:
                pass_cells = _cells_for_pass()

            gy, gx = pass_cells.pop()
            x0 = int(gx * cell_w)
            x1 = int(min((gx + 1) * cell_w, self.width))
            y0 = int(gy * cell_h)
            y1 = int(min((gy + 1) * cell_h, self.height))

            # 该网格内的自由像素
            cell_free = free_mask[y0:y1, x0:x1]
            if not np.any(cell_free):
                continue

            ys, xs = np.nonzero(cell_free)
            pick = self.rng.integers(0, len(xs))
            cy = y0 + int(ys[pick])
            cx = x0 + int(xs[pick])
            r = float(self.rng.uniform(r_min, r_max))

            # 避免一开始就穿墙
            if not self._circle_is_free(cx, cy, r, free_mask):
                continue

            # 避免起点附近生成动态障碍物
            if not self._far_from_start(cx, cy, r):
                continue

            # 避免终点附近生成动态障碍物
            if not self._far_from_goal(cx, cy, r):
                continue

            speed = float(self.rng.uniform(v_min, v_max))
            angle = float(self.rng.uniform(0, 2 * np.pi))
            vel = np.array(
                [speed * np.cos(angle), speed * np.sin(angle)], dtype=np.float32
            )

            new_ob = {"pos": np.array([float(cx), float(cy)]), "vel": vel, "radius": r}
            if self._non_overlap(new_ob, obstacles):
                obstacles.append(new_ob)

        if len(obstacles) < num_obstacles:
            raise RuntimeError(
                "Failed to place all dynamic obstacles. Try smaller radius or fewer obstacles."
            )

        return obstacles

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
        yy, xx = np.ogrid[: self.height, : self.width]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
        return bool(np.all(free_mask[mask]))

    def _non_overlap(self, ob, obstacles: List[dict]):
        for other in obstacles:
            d = np.linalg.norm(ob["pos"] - other["pos"])
            if d < (ob["radius"] + other["radius"] + 1.0):
                return False
        return True

    def _far_from_start(self, cx, cy, r):
        if not self.start_cells:
            return True
        min_dist = r + self.start_avoid_radius
        for sx, sy in self.start_cells:
            if (cx - sx) ** 2 + (cy - sy) ** 2 < min_dist**2:
                return False
        return True

    def _far_from_goal(self, cx, cy, r):
        if self.goal_cell is None:
            return True
        gx, gy = self.goal_cell
        min_dist = r + self.goal_avoid_radius
        return (cx - gx) ** 2 + (cy - gy) ** 2 >= min_dist**2

    def step(self):
        # 更新动态障碍物位置
        for ob in self.obstacles:
            prev_pos = ob["pos"].copy()
            ob["pos"] += ob["vel"] * self.dt

            # 碰到边界弹回
            x, y = ob["pos"]
            r = ob["radius"]

            if x - r < 1 or x + r > self.width - 2:
                ob["vel"][0] *= -1
                ob["pos"][0] = np.clip(ob["pos"][0], 1 + r, self.width - 2 - r)

            if y - r < 1 or y + r > self.height - 2:
                ob["vel"][1] *= -1
                ob["pos"][1] = np.clip(ob["pos"][1], 1 + r, self.height - 2 - r)

            # 与底图障碍物碰撞
            self._resolve_wall_collision(ob, prev_pos)

        # 障碍物之间的简单碰撞处理
        self._resolve_collisions()

    def _resolve_collisions(self):
        n = len(self.obstacles)
        for i in range(n):
            for j in range(i + 1, n):
                a = self.obstacles[i]
                b = self.obstacles[j]
                delta = b["pos"] - a["pos"]
                dist = float(np.linalg.norm(delta))
                min_dist = a["radius"] + b["radius"]
                if dist < min_dist and dist > 1e-6:
                    # 法向方向
                    n_vec = delta / dist
                    t_vec = np.array([-n_vec[1], n_vec[0]], dtype=np.float32)

                    # 速度分解
                    v1 = a["vel"]
                    v2 = b["vel"]
                    v1n = np.dot(v1, n_vec)
                    v1t = np.dot(v1, t_vec)
                    v2n = np.dot(v2, n_vec)
                    v2t = np.dot(v2, t_vec)

                    # 完全弹性碰撞（等质量）：交换法向分量
                    v1n_after = v2n
                    v2n_after = v1n
                    a["vel"] = v1n_after * n_vec + v1t * t_vec
                    b["vel"] = v2n_after * n_vec + v2t * t_vec

                    # 位置分离，避免嵌入
                    overlap = min_dist - dist
                    correction = n_vec * (overlap / 2 + 1e-3)
                    a["pos"] -= correction
                    b["pos"] += correction

    def _resolve_wall_collision(self, ob, prev_pos):
        # 若当前位置穿墙，尝试轴向回退并反弹
        if self._circle_is_free(
            ob["pos"][0], ob["pos"][1], ob["radius"], self.free_mask
        ):
            return

        # 先尝试仅回退 x
        test_pos = np.array([prev_pos[0], ob["pos"][1]], dtype=np.float32)
        if self._circle_is_free(test_pos[0], test_pos[1], ob["radius"], self.free_mask):
            ob["pos"] = test_pos
            ob["vel"][0] *= -1
            return

        # 再尝试仅回退 y
        test_pos = np.array([ob["pos"][0], prev_pos[1]], dtype=np.float32)
        if self._circle_is_free(test_pos[0], test_pos[1], ob["radius"], self.free_mask):
            ob["pos"] = test_pos
            ob["vel"][1] *= -1
            return

        # 两轴都不行，回退到上一步并反弹
        ob["pos"] = prev_pos
        ob["vel"] *= -1

    def set_obstacles(
        self, positions: np.ndarray, velocities: np.ndarray, radii: np.ndarray
    ):
        self.obstacles = []
        for i in range(len(positions)):
            self.obstacles.append(
                {
                    "pos": np.array(positions[i], dtype=np.float32),
                    "vel": np.array(velocities[i], dtype=np.float32),
                    "radius": float(radii[i]),
                }
            )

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
        sim_init = {
            "dt": float(args.dt),
            "seed": int(args.seed),
            "start_cells": world.start_cells,
            "goal_cell": world.goal_cell,
            "goal_value": world.goal_value,
            "obstacles_pos": init_pos,
            "obstacles_vel": init_vel,
            "obstacles_r": init_r,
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
