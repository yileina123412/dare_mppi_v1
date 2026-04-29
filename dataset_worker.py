import heapq
import os
import random
import time

import numpy as np
import torch

from dataset_parameter import *
from classes.env.env import Env

# 功能：为每个 episode 生成一张可视化图，包含全局地图、A * 路径、起终点、局部地图窗口、未来轨迹，方便调试。
def _save_episode_visualization(
    occ_map: np.ndarray,
    path_cells: list[tuple[int, int]],
    start_cell: tuple[int, int],
    goal_cell: tuple[int, int],
    episode_id: int,
):
    """Save one debug plot per episode.

    Visualizes:
      - global occupancy map
      - full A* path
      - start / goal
      - several local windows (LOCAL_MAP_SIZE) + their HORIZON future segments
    """

    # Local import to avoid matplotlib overhead when disabled.
    # 延迟导入matplotlib（避免不保存图片时的性能开销）
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    height, width = occ_map.shape
    out_dir = os.path.join(dataset_path, 'debug_plots')
    os.makedirs(out_dir, exist_ok=True)
    # 创建画布，绘制全局栅格地图
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(occ_map, cmap='gray', origin='upper')  # 灰度图：0=自由，1=障碍

    # Full path
    # 绘制A*全局路径
    px = [p[0] for p in path_cells]
    py = [p[1] for p in path_cells]
    ax.plot(px, py, color='cyan', linewidth=1.5, alpha=0.8, label='A* Path')

    # Start / goal
    # 绘制起点（绿色）、终点（红色）
    ax.plot(start_cell[0], start_cell[1], 'go', markersize=10, label='Start')
    ax.plot(goal_cell[0], goal_cell[1], 'ro', markersize=10, label='Goal')

    # Local windows + horizon segments
    # 绘制局部地图窗口 + 未来HORIZON步轨迹
    n = len(path_cells)
    if n >= 2:
         # 采样几个关键点（0、1/4、1/2、3/4路径处）
        sample_indices = [0, n // 4, n // 2, (3 * n) // 4]
        sample_indices = sorted(set(i for i in sample_indices if 0 <= i < n - 1))
        colors = ['tab:red', 'tab:green', 'tab:blue', 'tab:orange']
        half = LOCAL_MAP_SIZE // 2   # 局部地图半宽

        for idx, color in zip(sample_indices, colors):
            cur = path_cells[idx]
            # 绘制局部地图的矩形框（虚线）
            rect = patches.Rectangle(
                (cur[0] - half, cur[1] - half),
                LOCAL_MAP_SIZE,
                LOCAL_MAP_SIZE,
                linewidth=2,
                edgecolor=color,
                facecolor='none',
                linestyle='--',
                alpha=0.9,
            )
            ax.add_patch(rect)
            ax.plot(cur[0], cur[1], marker='o', color=color, markersize=6)
            # 绘制未来HORIZON步轨迹（不足则补最后一个点）
            future_path = path_cells[idx + 1 : idx + 1 + HORIZON]
            if len(future_path) > 0:
                while len(future_path) < HORIZON:
                    future_path.append(future_path[-1])
                fx = [p[0] for p in future_path]
                fy = [p[1] for p in future_path]
                ax.plot(fx, fy, color=color, linewidth=3, alpha=0.7, label=f'H{HORIZON} from {idx}')
                ax.plot(future_path[-1][0], future_path[-1][1], marker='s', color=color, markersize=7)

    ax.set_xlim(0, width - 1)
    ax.set_ylim(height - 1, 0)
    ax.set_title(f'Episode {episode_id} | H={HORIZON} | L={LOCAL_MAP_SIZE}')
    ax.legend(loc='upper right', fontsize=8)
    # 保存图片
    out_path = os.path.join(out_dir, f'episode_{episode_id:06d}.png')
    fig.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
# A * 算法的经典实现
def astar(grid, start, goal):
    """标准二维网格 A*。

    Args:
        grid: (H, W) uint8, 0=free, 1=obstacle
        start: (x, y)
        goal: (x, y)
    Returns:
        path_cells: list[(x,y)], empty if no path
    """

    if start == goal:
        return [start]

    height, width = grid.shape

    def in_bounds(x, y):
        return 0 <= x < width and 0 <= y < height

    def is_free(x, y):
        return grid[y, x] == 0

    def heuristic(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    open_heap = []
    heapq.heappush(open_heap, (heuristic(start, goal), start))

    came_from = {}
    g_score = {start: 0.0}
    closed = set()
    in_open = {start}

    while open_heap:
        _, current = heapq.heappop(open_heap)
        in_open.discard(current)

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        if current in closed:
            continue
        closed.add(current)

        cx, cy = current
        for dx, dy in neighbors:
            nx, ny = cx + dx, cy + dy
            if not in_bounds(nx, ny):
                continue
            if not is_free(nx, ny):
                continue

            # Prevent diagonal corner-cutting: for diagonal moves, both adjacent cardinals must be free.
            if dx != 0 and dy != 0:
                ax, ay = cx + dx, cy
                bx, by = cx, cy + dy
                if not (in_bounds(ax, ay) and in_bounds(bx, by)):
                    continue
                if not (is_free(ax, ay) and is_free(bx, by)):
                    continue

            step_cost = (dx * dx + dy * dy) ** 0.5
            tentative_g = g_score[current] + step_cost
            neighbor = (nx, ny)

            if tentative_g >= g_score.get(neighbor, float("inf")):
                continue

            came_from[neighbor] = current
            g_score[neighbor] = tentative_g
            f = tentative_g + heuristic(neighbor, goal)
            if neighbor not in in_open:
                heapq.heappush(open_heap, (f, neighbor))
                in_open.add(neighbor)

    return []

# 将障碍物向外膨胀 r 个栅格，生成 “安全版” 规划地图，避免路径贴墙。
def inflate_obstacles(occ_map: np.ndarray, radius_cells: int) -> np.ndarray:
    """Inflate obstacles for planning.

    Args:
        occ_map: (H, W) uint8, 0=free, 1=obstacle
        radius_cells: >=0, inflation radius in grid cells
    """

    r = int(radius_cells)
    if r <= 0:
        return occ_map

    # Prefer scipy for speed (declared in pyproject dependencies).
    from scipy import ndimage

    obstacles = occ_map.astype(bool)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    selem = (xx * xx + yy * yy) <= (r * r)
    inflated = ndimage.binary_dilation(obstacles, structure=selem)
    return inflated.astype(np.uint8)

# 膨胀障碍后，起终点可能被 “包住” 导致无路可走，因此恢复起终点周围 r 个栅格的原始地图。
def restore_base_map_near_points(
    inflated_map: np.ndarray,
    base_map: np.ndarray,
    points_xy: list[tuple[int, int]],
    clear_radius_cells: int,
) -> np.ndarray:
    """Undo *extra inflation* near given points.

    This restores inflated_map to base_map within a disk around each point.
    It keeps original obstacles but removes obstacles introduced by inflation.
    """

    r = int(clear_radius_cells)
    if r <= 0:
        return inflated_map

    height, width = base_map.shape
    out = inflated_map.copy()

    for x, y in points_xy:
        x = int(x)
        y = int(y)
        if not (0 <= x < width and 0 <= y < height):
            continue

        x0 = max(0, x - r)
        x1 = min(width, x + r + 1)
        y0 = max(0, y - r)
        y1 = min(height, y + r + 1)

        yy, xx = np.ogrid[y0 - y : y1 - y, x0 - x : x1 - x]
        mask = (xx * xx + yy * yy) <= (r * r)
        region = out[y0:y1, x0:x1]
        region_base = base_map[y0:y1, x0:x1]
        region[mask] = region_base[mask]
        out[y0:y1, x0:x1] = region

    return out

def crop_local_map(global_map, cell_pos, size=64):
    """以机器人当前位置为中心，截取局部地图"""
    half = size // 2
    # 填充边缘防越界 (1 代表障碍物)
    padded_map = np.pad(global_map, pad_width=half, mode='constant', constant_values=1)
    cx, cy = int(cell_pos[0]) + half, int(cell_pos[1]) + half
    local_map = padded_map[cy - half : cy + half, cx - half : cx + half]
    return local_map

# 兼容不同格式的原始地图，统一转为 “0 = 自由、1 = 障碍” 的标准栅格图。
def normalize_occupancy_map(raw_map: np.ndarray) -> np.ndarray:
    """Normalize a raw map into occupancy grid with 0=free, 1=obstacle."""

    grid = np.asarray(raw_map)
    if grid.ndim != 2:
        raise ValueError(f"Expected 2D map, got shape {grid.shape}")

    unique = np.unique(grid)
    unique_set = set(unique.tolist())

    # Common cases:
    # - {0,1}: already occupancy
    # - {1,255}: 1=obstacle, 255=free (needs remap)
    # - {0,255}: 0=obstacle, 255=free
    if unique_set.issubset({0, 1}):
        occ = grid.astype(np.uint8)
    elif 255 in unique_set:
        if 1 in unique_set:
            occ = (grid == 1).astype(np.uint8)
        else:
            occ = (grid == 0).astype(np.uint8)
    else:
        # Fallback: treat non-zero as obstacle
        occ = (grid != 0).astype(np.uint8)

    return occ
# 固定随机种子，让数据集生成结果可复现
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Ensure reproducibility in cuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class DatasetWorker:
    def __init__(self, meta_agent_id, global_step, device='cpu', save_image=False, greedy=False):
        assert TEST_N_AGENTS == 1, "Only 1 agent is supported for now"
        self.meta_agent_id = meta_agent_id
        self.global_step = global_step
        self.save_image = save_image
        self.device = device
        self.greedy = greedy

        # We only use Env to load the ground-truth map.
        self.env = Env(global_step, n_agent=TEST_N_AGENTS, plot=False, test=USE_TEST_DATASET)

        self.episode_data = dict()
        self.perf_metrics = dict()

    def run_episode(self):
        # Make sure metrics keys always exist to avoid driver KeyError.
        self.perf_metrics["success_rate"] = False
        self.perf_metrics["travel_dist"] = 0.0

        # Reproducible per-episode seed (avoid collisions across Ray workers).
        seed = (time.time_ns() + 1000003 * int(self.meta_agent_id) + 9176 * int(self.global_step)) & 0xFFFFFFFF
        set_random_seed(int(seed))

        def _emit_empty_episode():
            self.episode_data["img"] = np.zeros((0, 1, LOCAL_MAP_SIZE, LOCAL_MAP_SIZE), dtype=np.float32)
            self.episode_data["local_goal"] = np.zeros((0, 2), dtype=np.float32)
            self.episode_data["action"] = np.zeros((0, HORIZON, 2), dtype=np.float32)
            self.episode_data["state"] = np.zeros((0, 2), dtype=np.float32)
            self.episode_data["episode_end"] = np.asarray([0], dtype=np.int32)

        # 1) Load and normalize global map to occupancy grid: 0=free, 1=obstacle
        raw_map = self.env.ground_truth_info.map
        occ_map = normalize_occupancy_map(raw_map)

        free_cells = np.argwhere(occ_map == 0)  # (N,2) in (y,x)
        if free_cells.shape[0] < 2:
            _emit_empty_episode()
            return

        # 2) Sample start/goal first (on original map), then inflate obstacles for planning.
        #    If inflation blocks a path, resample start/goal.
        path_cells = []
        start_cell = (0, 0)
        goal_cell = (0, 0)
        for _ in range(int(ASTAR_MAX_SAMPLE_TRIES)):
            start_idx = random.randrange(free_cells.shape[0])
            goal_idx = random.randrange(free_cells.shape[0])
            tries = 0
            while goal_idx == start_idx and tries < 50:
                goal_idx = random.randrange(free_cells.shape[0])
                tries += 1

            sy, sx = free_cells[start_idx]
            gy, gx = free_cells[goal_idx]
            start_cell = (int(sx), int(sy))
            goal_cell = (int(gx), int(gy))

            plan_map = occ_map
            if int(ASTAR_OBSTACLE_INFLATION_RADIUS) > 0:
                plan_map = inflate_obstacles(occ_map, int(ASTAR_OBSTACLE_INFLATION_RADIUS))
                plan_map = restore_base_map_near_points(
                    inflated_map=plan_map,
                    base_map=occ_map,
                    points_xy=[start_cell, goal_cell],
                    clear_radius_cells=int(ASTAR_START_GOAL_CLEAR_RADIUS),
                )

            path_cells = astar(plan_map, start_cell, goal_cell)
            if len(path_cells) >= 2:
                break

        if len(path_cells) < 2:
            _emit_empty_episode()
            return

        # Optional: one debug plot per episode
        if self.save_image:
            _save_episode_visualization(
                occ_map=occ_map,
                path_cells=path_cells,
                start_cell=start_cell,
                goal_cell=goal_cell,
                episode_id=int(self.global_step),
            )

        img_list = []
        local_goal_list = []
        action_list = []
        state_list = []

        # 4) Sliding window along path
        for i in range(len(path_cells) - 1):
            current_cell = path_cells[i]

            # a) Crop local occupancy map (pad with 1 at boundaries)
            local_map = crop_local_map(occ_map, current_cell, size=LOCAL_MAP_SIZE).astype(np.float32)
            local_map = np.expand_dims(local_map, axis=0)  # (1, LOCAL_MAP_SIZE, LOCAL_MAP_SIZE)

            # b) Future H-step path with padding (hover at goal)
            future_path = path_cells[i + 1 : i + 1 + HORIZON]
            if len(future_path) == 0:
                break
            while len(future_path) < HORIZON:
                future_path.append(future_path[-1])

            # c) Relative trajectory in cell coordinates
            rel_traj = np.asarray(future_path, dtype=np.float32) - np.asarray(current_cell, dtype=np.float32)

            # d) Local goal is the last relative displacement
            local_goal = rel_traj[-1]

            img_list.append(local_map)
            local_goal_list.append(local_goal)
            action_list.append(rel_traj)
            state_list.append(np.asarray(current_cell, dtype=np.float32))

        # 5) Pack episode data
        num_samples = len(img_list)
        self.episode_data["img"] = np.asarray(img_list, dtype=np.float32)
        self.episode_data["local_goal"] = np.asarray(local_goal_list, dtype=np.float32)
        self.episode_data["action"] = np.asarray(action_list, dtype=np.float32)
        self.episode_data["state"] = np.asarray(state_list, dtype=np.float32)
        self.episode_data["episode_end"] = np.asarray([num_samples], dtype=np.int32)

        self.perf_metrics["success_rate"] = num_samples > 0
        self.perf_metrics["travel_dist"] = float(len(path_cells))
