#!/usr/bin/env python3
import argparse
import gzip
import os
import pickle
import heapq
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

try:
    from scipy.ndimage import binary_erosion
except ImportError:
    binary_erosion = None


@dataclass
class PatrolObstacle:
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    path_a: np.ndarray
    path_b: np.ndarray


class DynamicEnv:
    def __init__(
        self,
        base_map: np.ndarray,
        dt: float,
        num_obstacles: int,
        radius_range: Tuple[float, float],
        speed_range: Tuple[float, float],
        min_segment_len: float,
        seed: int,
        goal_value: int = 209,
        start_avoid_radius: float = 25.0,
        goal_avoid_radius: float = 25.0,
        path_bias_prob: float = 0.5,
        path_bias_radius: float = 80.0,
        spawn_min_dist: float = 25.0,
        goal_wall_clearance: float = 5.0,  # 【新增】：终点离墙的最小安全距离
    ) -> None:
        if base_map.ndim != 2:
            raise ValueError(f"Expected 2D map, got {base_map.shape}")
        self.base_map = base_map.astype(np.uint8)
        self.height, self.width = base_map.shape
        self.dt = float(dt)
        self.rng = np.random.default_rng(int(seed))
        self.goal_value = int(goal_value)
        self.start_avoid_radius = float(start_avoid_radius)
        self.goal_avoid_radius = float(goal_avoid_radius)
        self.goal_wall_clearance = float(goal_wall_clearance)

        self.free_mask = self._free_mask(self.base_map)
        self.start_cells = self._find_start_cells(self.base_map)
        self.goal_cell = self._sample_goal_cell()

        self.ref_path = self._run_astar()

        self.obstacles: List[PatrolObstacle] = self._spawn_patrol_obstacles(
            num_obstacles=num_obstacles,
            radius_range=radius_range,
            speed_range=speed_range,
            min_segment_len=min_segment_len,
            bias_prob=path_bias_prob,
            bias_radius=path_bias_radius,
            spawn_min_dist=spawn_min_dist,
        )

    @staticmethod
    def _free_mask(grid: np.ndarray) -> np.ndarray:
        return (grid > 150) | ((grid <= 80) & (grid >= 50))

    @staticmethod
    def _find_start_cells(grid: np.ndarray) -> List[Tuple[int, int]]:
        ys, xs = np.nonzero(grid == 208)
        return list(zip(xs.tolist(), ys.tolist()))

    def _sample_goal_cell(self) -> Optional[Tuple[int, int]]:
        # 【核心优化】：对自由空间进行“腐蚀”，剔除掉贴墙的像素
        safe_mask = self.free_mask.copy()
        if self.goal_wall_clearance > 0 and binary_erosion is not None:
            r = int(np.ceil(self.goal_wall_clearance))
            yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
            kernel = (xx**2 + yy**2) <= r**2
            safe_mask = binary_erosion(safe_mask, structure=kernel)

        free_cells = np.argwhere(safe_mask)
        if len(free_cells) == 0:
            print(
                "⚠️ Warning: goal-wall-clearance is too large, falling back to all free space."
            )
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

    def _run_astar(self) -> List[Tuple[int, int]]:
        if not self.start_cells or not self.goal_cell:
            return []
        start = self.start_cells[0]
        goal = self.goal_cell

        def heuristic(a, b):
            return np.hypot(a[0] - b[0], a[1] - b[1])

        count = 0
        open_set = [(heuristic(start, goal), count, start)]
        came_from = {}
        g_score = {start: 0.0}
        neighbors = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ]

        while open_set:
            _, _, current = heapq.heappop(open_set)
            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                return path
            cx, cy = current
            for dx, dy in neighbors:
                nx, ny = cx + dx, cy + dy
                if (
                    0 <= nx < self.width
                    and 0 <= ny < self.height
                    and self.free_mask[ny, nx]
                ):
                    tentative = g_score[current] + np.hypot(dx, dy)
                    neighbor = (nx, ny)
                    if tentative < g_score.get(neighbor, float("inf")):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative
                        count += 1
                        heapq.heappush(
                            open_set,
                            (tentative + heuristic(neighbor, goal), count, neighbor),
                        )
        return []

    def _circle_is_free(self, cx: float, cy: float, r: float) -> bool:
        if (
            cx - r < 1
            or cx + r > self.width - 2
            or cy - r < 1
            or cy + r > self.height - 2
        ):
            return False
        yy, xx = np.ogrid[: self.height, : self.width]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
        return bool(np.all(self.free_mask[mask]))

    def _find_patrol_endpoints(
        self, cx: float, cy: float, r: float, angle: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        dx, dy = np.cos(angle), np.sin(angle)
        step_size = 2.0
        fx, fy = cx, cy
        while self._circle_is_free(fx + dx * step_size, fy + dy * step_size, r):
            fx += dx * step_size
            fy += dy * step_size
        bx, by = cx, cy
        while self._circle_is_free(bx - dx * step_size, by - dy * step_size, r):
            bx -= dx * step_size
            by -= dy * step_size
        return np.array([fx, fy], dtype=np.float32), np.array(
            [bx, by], dtype=np.float32
        )

    @staticmethod
    def _segment_far_from_point(
        p0: np.ndarray, p1: np.ndarray, pt: np.ndarray, min_dist: float
    ) -> bool:
        line_vec = p1 - p0
        pt_vec = pt - p0
        line_len2 = np.dot(line_vec, line_vec)
        if line_len2 == 0:
            return np.linalg.norm(pt - p0) >= min_dist
        t = max(0.0, min(1.0, np.dot(pt_vec, line_vec) / line_len2))
        proj = p0 + t * line_vec
        return np.linalg.norm(pt - proj) >= min_dist

    def _spawn_patrol_obstacles(
        self,
        num_obstacles: int,
        radius_range: Tuple[float, float],
        speed_range: Tuple[float, float],
        min_segment_len: float,
        bias_prob: float,
        bias_radius: float,
        spawn_min_dist: float,
    ) -> List[PatrolObstacle]:
        obstacles: List[PatrolObstacle] = []
        spawned_centers: List[Tuple[float, float]] = []
        r_min, r_max = radius_range
        v_min, v_max = speed_range

        all_free_cells = np.argwhere(self.free_mask)
        if len(all_free_cells) == 0:
            raise RuntimeError("No free cells in map.")
        path_arr = np.array(self.ref_path) if self.ref_path else None

        tries = 0
        max_tries = num_obstacles * 3000

        while len(obstacles) < num_obstacles and tries < max_tries:
            tries += 1
            is_path_biased = (
                (path_arr is not None)
                and (len(path_arr) > 0)
                and (self.rng.random() < bias_prob)
            )

            if is_path_biased:
                idx = self.rng.integers(0, len(path_arr))
                px, py = path_arr[idx]
                ang = self.rng.uniform(0.0, 2 * np.pi)
                rad = self.rng.uniform(0.0, bias_radius)
                cx = px + rad * np.cos(ang)
                cy = py + rad * np.sin(ang)
                cx = np.clip(cx, 0, self.width - 1)
                cy = np.clip(cy, 0, self.height - 1)
                if not self.free_mask[int(cy), int(cx)]:
                    continue
            else:
                cy, cx = all_free_cells[self.rng.integers(0, len(all_free_cells))]

            cx, cy = float(cx), float(cy)
            r = float(self.rng.uniform(r_min, r_max))

            if not self._circle_is_free(cx, cy, r):
                continue

            if spawn_min_dist > 0:
                clumped = False
                for ox, oy in spawned_centers:
                    if (cx - ox) ** 2 + (cy - oy) ** 2 < spawn_min_dist**2:
                        clumped = True
                        break
                if clumped:
                    continue

            angle = float(self.rng.uniform(0.0, 2 * np.pi))
            p0, p1 = self._find_patrol_endpoints(cx, cy, r, angle)
            if np.linalg.norm(p1 - p0) < float(min_segment_len):
                continue

            too_close = False
            if self.start_cells:
                for sx, sy in self.start_cells:
                    pt = np.array([sx, sy], dtype=np.float32)
                    if not self._segment_far_from_point(
                        p0, p1, pt, r + self.start_avoid_radius
                    ):
                        too_close = True
                        break
            if too_close:
                continue

            if self.goal_cell is not None:
                gx, gy = self.goal_cell
                pt = np.array([gx, gy], dtype=np.float32)
                if not self._segment_far_from_point(
                    p0, p1, pt, r + self.goal_avoid_radius
                ):
                    continue

            speed = float(self.rng.uniform(v_min, v_max))
            direction = p1 - p0
            vel = (direction / np.linalg.norm(direction)) * speed

            obstacles.append(
                PatrolObstacle(
                    pos=p0.copy(),
                    vel=vel.astype(np.float32),
                    radius=r,
                    path_a=p0.copy(),
                    path_b=p1.copy(),
                )
            )
            spawned_centers.append((cx, cy))

        if len(obstacles) < num_obstacles:
            print(
                f"⚠️ Warning: Spawned {len(obstacles)}/{num_obstacles} obstacles. Space is crowded."
            )

        return obstacles

    def step(self) -> None:
        for ob in self.obstacles:
            prev_pos = ob.pos.copy()
            ob.pos += ob.vel * self.dt
            ab = ob.path_b - ob.path_a
            if np.linalg.norm(ab) > 1e-6:
                t = np.dot(ob.pos - ob.path_a, ab) / np.dot(ab, ab)
                if t <= 0.0 or t >= 1.0:
                    ob.vel *= -1
                    ob.pos = prev_pos

    def get_obstacle_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        positions = np.array([ob.pos for ob in self.obstacles], dtype=np.float32)
        velocities = np.array([ob.vel for ob in self.obstacles], dtype=np.float32)
        radii = np.array([ob.radius for ob in self.obstacles], dtype=np.float32)
        return positions, velocities, radii


class OccupancyRenderer:
    def __init__(self, env: DynamicEnv) -> None:
        self.env = env

    def render(self) -> np.ndarray:
        grid = self.env.base_map.copy()
        if self.env.goal_cell is not None:
            gx, gy = self.env.goal_cell
            if 0 <= gx < self.env.width and 0 <= gy < self.env.height:
                grid[gy, gx] = self.env.goal_value
        yy, xx = np.indices(grid.shape)
        for ob in self.env.obstacles:
            cx, cy = ob.pos
            r = ob.radius
            grid[(xx - cx) ** 2 + (yy - cy) ** 2 <= r**2] = 127
        return grid


def load_base_map(png_path: str) -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(png_path).convert("L"), dtype=np.uint8)


def dump_compressed(data: dict, out_path: str, compress: str = "lz4") -> None:
    if compress.lower() == "lz4":
        try:
            import importlib

            lz4_frame = importlib.import_module("lz4.frame")
            with lz4_frame.open(out_path, mode="wb") as f:
                f.write(pickle.dumps(data))
            return
        except Exception:
            pass
    with gzip.open(out_path, "wb") as f:
        pickle.dump(data, f)


def save_init_config(
    out_path: str,
    base_map: np.ndarray,
    base_map_path: str,
    goal_cell: Optional[Tuple[int, int]],
    goal_value: int,
    env: DynamicEnv,
    compress: str,
    embed_base_map: bool,
) -> None:
    positions, velocities, radii = env.get_obstacle_state()
    payload = {
        "base_map_path": base_map_path,
        "base_map": base_map if embed_base_map else None,
        "format": "dynamic_obstacles_init_v1",
        "goal_cell": goal_cell,
        "goal_value": int(goal_value),
        "dt": float(env.dt),
        "seed": int(env.rng.bit_generator._seed_seq.entropy),
        "obstacles_pos": positions,
        "obstacles_vel": velocities,
        "obstacles_r": radii,
        "obstacles_path_a": np.array(
            [ob.path_a for ob in env.obstacles], dtype=np.float32
        ),
        "obstacles_path_b": np.array(
            [ob.path_b for ob in env.obstacles], dtype=np.float32
        ),
        "obstacles_speed": np.linalg.norm(velocities, axis=1),
    }
    dump_compressed(payload, out_path, compress=compress)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dynamic env generator with Safe Goal Spawning"
    )

    # 【优化1】：核心目标参数，既可以是 "1" 也可以是 "/path/to/1.png"
    parser.add_argument(
        "target", type=str, help="地图编号(如 '1') 或 PNG文件的完整路径"
    )

    # 【优化2】：配置默认文件夹。输入和输出的默认路径都直接写在这里
    parser.add_argument(
        "--map-dir",
        type=str,
        default="/home/furina/code_learnning/DARE/maps_test",
        help="默认底图文件夹",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="obs_dynamic_maps_test/maps",
        help="默认生成的动态环境保存文件夹",
    )

    # 原有的其他参数保持不变
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--num-obstacles", type=int, default=20)
    parser.add_argument("--radius-min", type=float, default=4.0)
    parser.add_argument("--radius-max", type=float, default=8.0)
    parser.add_argument("--speed-min", type=float, default=6.0)
    parser.add_argument("--speed-max", type=float, default=12.0)
    parser.add_argument("--min-segment-len", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--goal-value", type=int, default=209)
    parser.add_argument("--start-avoid-radius", type=float, default=35.0)
    parser.add_argument("--goal-avoid-radius", type=float, default=25.0)

    parser.add_argument(
        "--goal-wall-clearance",
        type=float,
        default=15.0,
        help="终点离墙壁的最小安全像素距离",
    )

    parser.add_argument("--path-bias-prob", type=float, default=0.07)
    parser.add_argument("--path-bias-radius", type=float, default=80.0)
    parser.add_argument("--spawn-min-dist", type=float, default=25.0)
    parser.add_argument(
        "--compress", type=str, default="lz4", choices=["lz4", "pickle"]
    )
    parser.add_argument("--embed-base-map", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    # ==========================================
    # 【智能路径解析逻辑】
    # ==========================================
    if args.target.endswith(".png"):
        # 传入的是完整路径
        map_png = args.target
        base_name = os.path.splitext(os.path.basename(map_png))[0]
    else:
        # 传入的是数字编号
        base_name = args.target
        map_png = os.path.join(args.map_dir, f"{base_name}.png")

    if not os.path.exists(map_png):
        raise FileNotFoundError(f"找不到底图文件: {map_png}")

    print(f"📂 正在加载底图: {map_png}")

    base_map = load_base_map(map_png)
    env = DynamicEnv(
        base_map=base_map,
        dt=args.dt,
        num_obstacles=args.num_obstacles,
        radius_range=(args.radius_min, args.radius_max),
        speed_range=(args.speed_min, args.speed_max),
        min_segment_len=args.min_segment_len,
        seed=args.seed,
        goal_value=args.goal_value,
        start_avoid_radius=args.start_avoid_radius,
        goal_avoid_radius=args.goal_avoid_radius,
        path_bias_prob=args.path_bias_prob,
        path_bias_radius=args.path_bias_radius,
        spawn_min_dist=args.spawn_min_dist,
        goal_wall_clearance=args.goal_wall_clearance,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(
        args.out_dir,
        f"dynamic_init_{base_name}.pkl.lz4"
        if args.compress == "lz4"
        else f"dynamic_init_{base_name}.pkl.gz",
    )
    save_init_config(
        out_path=out_path,
        base_map=base_map,
        base_map_path=map_png,
        goal_cell=env.goal_cell,
        goal_value=args.goal_value,
        env=env,
        compress=args.compress,
        embed_base_map=args.embed_base_map,
    )
    print(f"💾 Saved init config: {out_path}")
    print("-" * 50)

    if args.no_gui:
        return

    # ==========================
    # 可视化渲染 (保持原有逻辑)
    # ==========================
    fig, ax = plt.subplots()
    ax.imshow(env.base_map, cmap="gray", vmin=0, vmax=255)
    ax.set_title("Safe Goal & Path-Biased Obstacles")

    if env.ref_path:
        ref_arr = np.array(env.ref_path)
        ax.plot(
            ref_arr[:, 0],
            ref_arr[:, 1],
            "y:",
            lw=2,
            alpha=0.5,
            label="Underlying Reference Path",
        )

    if env.start_cells:
        sx, sy = env.start_cells[0]
        ax.add_patch(
            plt.Circle(
                (sx, sy), args.start_avoid_radius, color="cyan", alpha=0.1, zorder=1
            )
        )
        ax.scatter(
            [sx],
            [sy],
            c="cyan",
            s=120,
            marker="o",
            edgecolors="black",
            zorder=5,
            label="Start",
        )

    if env.goal_cell is not None:
        gx, gy = env.goal_cell
        ax.add_patch(
            plt.Circle(
                (gx, gy), args.goal_avoid_radius, color="lime", alpha=0.1, zorder=1
            )
        )
        ax.add_patch(
            plt.Circle(
                (gx, gy),
                args.goal_wall_clearance,
                edgecolor="yellow",
                facecolor="none",
                lw=1.0,
                zorder=4,
                label="Goal Wall Clearance",
            )
        )
        ax.scatter(
            [gx],
            [gy],
            c="lime",
            s=160,
            marker="X",
            edgecolors="black",
            zorder=5,
            label="Goal",
        )

    obs_patches = []
    for ob in env.obstacles:
        circle = plt.Circle(
            (ob.pos[0], ob.pos[1]),
            ob.radius,
            edgecolor="red",
            facecolor="none",
            lw=1.5,
            zorder=3,
        )
        ax.add_patch(circle)
        obs_patches.append(circle)
        ax.plot(
            [ob.path_a[0], ob.path_b[0]],
            [ob.path_a[1], ob.path_b[1]],
            "r--",
            lw=0.8,
            zorder=2,
        )

    ax.legend(loc="upper right")

    def update(_):
        env.step()
        for i, ob in enumerate(env.obstacles):
            obs_patches[i].center = (ob.pos[0], ob.pos[1])
        return obs_patches

    _ = FuncAnimation(fig, update, frames=500, interval=50, blit=True)
    plt.show()


if __name__ == "__main__":
    main()
