import argparse
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _min_pool_2x2(img: np.ndarray) -> np.ndarray:
    """Min-pool downsample by 2 (H,W)->(H/2,W/2)."""

    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale, got {img.shape}")

    h, w = img.shape
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"Expected even H,W for 2x2 pooling, got {img.shape}")

    # (H/2,2,W/2,2) -> min
    return img.reshape(h // 2, 2, w // 2, 2).min(axis=(1, 3))


def load_occ_map_from_maps_train(
    maps_dir: str,
    rng: np.random.Generator,
    index: Optional[int] = None,
) -> Tuple[np.ndarray, str]:
    """Load a random map from maps_train and convert to occupancy (0 free, 1 obstacle).

    This matches the logic in classes/env/env.py::Env.import_ground_truth:
      - read png as grayscale
      - block_reduce with 2x2 min pooling (-> 250x250)
      - free_mask := (val > 150) or (50 <= val <= 80)
      - occupied := not free_mask

    Returns:
      occ_map: (250,250) uint8, 0=free,1=obstacle
      map_name: filename
    """

    maps_dir = os.path.expanduser(maps_dir)
    files = [f for f in sorted(os.listdir(maps_dir)) if f.lower().endswith(".png")]
    if not files:
        raise RuntimeError(f"No .png maps found in {maps_dir}")

    if index is None:
        map_name = files[int(rng.integers(0, len(files)))]
    else:
        map_name = files[int(index) % len(files)]

    # Use PIL to avoid skimage dependency in this script.
    from PIL import Image

    raw = np.array(Image.open(os.path.join(maps_dir, map_name)).convert("L"), dtype=np.uint8)
    pooled = _min_pool_2x2(raw)

    free_mask = (pooled > 150) | ((pooled <= 80) & (pooled >= 50))
    occ = (~free_mask).astype(np.uint8)

    return occ, map_name


def crop_local_map(occ_map: np.ndarray, cell_xy: np.ndarray, size: int = 64) -> np.ndarray:
    """Crop a local map centered at cell_xy, padding with obstacles (1)."""

    half = int(size) // 2
    padded = np.pad(occ_map.astype(np.uint8), pad_width=half, mode="constant", constant_values=1)
    cx = int(np.rint(cell_xy[0])) + half
    cy = int(np.rint(cell_xy[1])) + half
    local = padded[cy - half : cy + half, cx - half : cx + half]
    if local.shape != (size, size):
        raise RuntimeError(f"Unexpected local crop shape {local.shape} (size={size})")
    return local


def inflate_obstacles(occ_map: np.ndarray, radius_cells: int) -> np.ndarray:
    """Inflate obstacles for planning; returns uint8 (0 free, 1 obstacle)."""

    r = int(radius_cells)
    if r <= 0:
        return occ_map.astype(np.uint8)

    from scipy import ndimage

    obstacles = occ_map.astype(bool)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    selem = (xx * xx + yy * yy) <= (r * r)
    inflated = ndimage.binary_dilation(obstacles, structure=selem)
    return inflated.astype(np.uint8)


def restore_base_map_near_points(
    inflated_map: np.ndarray,
    base_map: np.ndarray,
    points_xy: list[Tuple[int, int]],
    clear_radius_cells: int,
) -> np.ndarray:
    """Undo extra inflation near points by restoring base_map inside a disk."""

    r = int(clear_radius_cells)
    if r <= 0:
        return inflated_map.astype(np.uint8)

    h, w = base_map.shape
    out = inflated_map.astype(np.uint8).copy()

    for x, y in points_xy:
        x = int(x)
        y = int(y)
        if not (0 <= x < w and 0 <= y < h):
            continue

        x0 = max(0, x - r)
        x1 = min(w, x + r + 1)
        y0 = max(0, y - r)
        y1 = min(h, y + r + 1)

        yy, xx = np.ogrid[y0 - y : y1 - y, x0 - x : x1 - x]
        mask = (xx * xx + yy * yy) <= (r * r)
        region = out[y0:y1, x0:x1]
        region_base = base_map[y0:y1, x0:x1]
        region[mask] = region_base[mask]
        out[y0:y1, x0:x1] = region

    return out


def astar(grid: np.ndarray, start_xy: Tuple[int, int], goal_xy: Tuple[int, int]):
    """A* on 2D occupancy grid.

    grid: (H,W) uint8, 0=free,1=obstacle
    start_xy/goal_xy: (x,y)

    Includes diagonal corner-cutting prevention (same as dataset_worker.py).
    """

    import heapq

    grid = grid.astype(np.uint8)
    h, w = grid.shape

    def in_bounds(x, y):
        return 0 <= x < w and 0 <= y < h

    def is_free(x, y):
        return grid[y, x] == 0

    def heuristic(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    if start_xy == goal_xy:
        return [start_xy]

    if not (in_bounds(*start_xy) and in_bounds(*goal_xy)):
        return []
    if not (is_free(*start_xy) and is_free(*goal_xy)):
        return []

    neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    open_heap = []
    heapq.heappush(open_heap, (heuristic(start_xy, goal_xy), start_xy))

    came_from = {}
    g_score = {start_xy: 0.0}
    closed = set()
    in_open = {start_xy}

    while open_heap:
        _, current = heapq.heappop(open_heap)
        in_open.discard(current)

        if current == goal_xy:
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

            # prevent diagonal corner-cutting
            if dx != 0 and dy != 0:
                ax, ay = cx + dx, cy
                bx, by = cx, cy + dy
                if not (in_bounds(ax, ay) and in_bounds(bx, by)):
                    continue
                if not (is_free(ax, ay) and is_free(bx, by)):
                    continue

            step_cost = math.hypot(dx, dy)
            tentative = g_score[current] + step_cost
            neighbor = (nx, ny)

            if tentative >= g_score.get(neighbor, float("inf")):
                continue

            came_from[neighbor] = current
            g_score[neighbor] = tentative
            f = tentative + heuristic(neighbor, goal_xy)
            if neighbor not in in_open:
                heapq.heappush(open_heap, (f, neighbor))
                in_open.add(neighbor)

    return []


def sample_free_cell(occ: np.ndarray, rng: np.random.Generator) -> Tuple[int, int]:
    free = np.argwhere(occ == 0)
    if len(free) == 0:
        raise RuntimeError("Map has no free cells")
    y, x = free[int(rng.integers(0, len(free)))]
    return int(x), int(y)


def closest_path_index(path_xy: np.ndarray, pos_xy: np.ndarray) -> int:
    d2 = np.sum((path_xy - pos_xy[None, :]) ** 2, axis=1)
    return int(np.argmin(d2))


def project_to_free(occ: np.ndarray, pos_xy: np.ndarray, max_r: int = 3) -> np.ndarray:
    h, w = occ.shape
    x0 = int(np.rint(pos_xy[0]))
    y0 = int(np.rint(pos_xy[1]))
    if 0 <= x0 < w and 0 <= y0 < h and occ[y0, x0] == 0:
        return np.asarray([x0, y0], dtype=np.float32)

    for r in range(1, max_r + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                x = x0 + dx
                y = y0 + dy
                if 0 <= x < w and 0 <= y < h and occ[y, x] == 0:
                    return np.asarray([x, y], dtype=np.float32)

    return np.asarray([x0, y0], dtype=np.float32)


def compute_mppi_costs(
    occ: np.ndarray,
    pos0_xy: np.ndarray,
    actions_k_t_2: np.ndarray,
    local_goal_abs_xy: np.ndarray,
    alpha: float,
    beta: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized cost computation on the *global* occupancy map.

    actions_k_t_2: (K,T,2) delta actions in cell coordinates.

    Returns:
      J: (K,)
      traj_xy: (K,T+1,2) absolute
      coll_mask: (K,T+1) bool
    """

    occ = occ.astype(np.uint8)
    h, w = occ.shape

    K, T, _ = actions_k_t_2.shape

    traj = np.zeros((K, T + 1, 2), dtype=np.float32)
    traj[:, 0, :] = pos0_xy[None, :]
    traj[:, 1:, :] = pos0_xy[None, None, :] + np.cumsum(actions_k_t_2.astype(np.float32), axis=1)

    xy = np.rint(traj).astype(np.int32)
    x = xy[..., 0]
    y = xy[..., 1]
    inb = (x >= 0) & (x < w) & (y >= 0) & (y < h)

    coll = np.ones((K, T + 1), dtype=bool)
    coll[inb] = occ[y[inb], x[inb]] > 0

    coll_cost = coll.sum(axis=1).astype(np.float32)

    final_xy = traj[:, -1, :]
    goal_cost = np.linalg.norm(final_xy - local_goal_abs_xy[None, :], axis=1).astype(np.float32)

    J = alpha * coll_cost + beta * goal_cost
    return J, traj, coll


def softmax_weights(costs: np.ndarray, lamb: float) -> np.ndarray:
    costs = costs.astype(np.float32)
    lam = float(lamb)
    if lam <= 0:
        raise ValueError(f"lambda must be >0, got {lamb}")

    c0 = costs.min()
    w = np.exp(-(costs - c0) / lam)
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        return np.ones_like(w) / float(len(w))
    return w / s


@dataclass
class SimulationConfig:
    K: int = 64
    local_map_size: int = 64
    lookahead: int = 32  # local-goal index offset along global path
    execute_steps: int = 4
    replans: int = 80

    alpha: float = 5.0
    beta: float = 1.0
    lamb: float = 5.0

    sample_stride: int = 8


class Simulation:
    def __init__(
        self,
        occ_map: np.ndarray,
        global_path_xy: np.ndarray,
        policy,
        device: str,
        cfg: SimulationConfig,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
    ):
        self.occ = occ_map.astype(np.uint8)
        self.global_path = global_path_xy.astype(np.float32)
        self.policy = policy
        self.device = device
        self.cfg = cfg

        self.pos = start_xy.astype(np.float32)
        self.goal = goal_xy.astype(np.float32)

        # local-goal semantics follow dataset_worker:
        # local_goal_rel := path[i+h] - current_pos (in cell coords)
        self.local_goal_abs = self.global_path[min(cfg.lookahead, len(self.global_path) - 1)].copy()
        self.local_goal_rel = self.local_goal_abs - self.pos

        self.last_candidates = None
        self.last_fused = None

    def _compute_local_goal(self):
        idx = closest_path_index(self.global_path, self.pos)
        idx2 = min(idx + int(self.cfg.lookahead), len(self.global_path) - 1)
        self.local_goal_abs = self.global_path[idx2].copy()
        self.local_goal_rel = self.local_goal_abs - self.pos

    def _build_obs(self) -> dict:
        # obs shapes should match ExplorationMapDataset:
        # image: (B,To,1,H,W) float in [0,1]
        # agent_pos: (B,To,2) (here we feed local_goal_rel)
        To = int(getattr(self.policy, "n_obs_steps", 2))
        size = int(self.cfg.local_map_size)

        local_occ = crop_local_map(self.occ, self.pos, size=size).astype(np.float32)
        local_img = local_occ  # 0 free, 1 obstacle

        img = local_img[None, None, :, :]  # (1,1,H,W)
        img = np.repeat(img, To, axis=0)  # (To,1,H,W)
        img = img[None, :, :, :, :]  # (B,To,1,H,W)

        goal_rel = np.repeat(self.local_goal_rel[None, :], To, axis=0)  # (To,2)
        goal_rel = goal_rel[None, :, :]  # (B,To,2)

        obs = {
            "image": torch.from_numpy(img).to(self.device),
            "agent_pos": torch.from_numpy(goal_rel.astype(np.float32)).to(self.device),
        }
        return obs

    def step_replan(self) -> bool:
        self._compute_local_goal()

        obs = self._build_obs()

        with torch.no_grad():
            result = self.policy.predict_action(obs, n_samples=int(self.cfg.K))

        action_pred = result["action_pred"].detach().cpu().numpy()
        # policy output shapes:
        # - K==1: action_pred (B, T, 2)
        # - K>1 : action_pred (B, K, T, 2)
        if action_pred.ndim == 3:
            actions_k_t_2 = action_pred[0:1, :, :]  # (1,T,2)
        elif action_pred.ndim == 4:
            actions_k_t_2 = action_pred[0]  # (K,T,2)
        else:
            raise ValueError(f"Unexpected action_pred shape: {action_pred.shape}")

        costs, traj_k, _coll = compute_mppi_costs(
            occ=self.occ,
            pos0_xy=self.pos,
            actions_k_t_2=actions_k_t_2,
            local_goal_abs_xy=self.local_goal_abs,
            alpha=float(self.cfg.alpha),
            beta=float(self.cfg.beta),
        )

        w = softmax_weights(costs, float(self.cfg.lamb))

        fused = np.sum(traj_k * w[:, None, None], axis=0)  # (T+1,2)
        self.last_candidates = traj_k
        self.last_fused = fused

        # execute a few steps along fused trajectory
        step_idx = min(int(self.cfg.execute_steps), fused.shape[0] - 1)
        new_pos = fused[step_idx]
        new_pos = project_to_free(self.occ, new_pos, max_r=3)
        self.pos = new_pos

        done = np.linalg.norm(self.pos - self.goal) < 1.5
        return bool(done)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Test Diffusion-Guided MPPI on a random maps_train map (large map), "
            "using dataset_worker-style inflated A* and local 64x64 crops."
        )
    )

    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to a workspace checkpoint, e.g. runs/.../checkpoints/latest.ckpt",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--maps-dir", type=str, default="maps_train")
    parser.add_argument("--map-index", type=int, default=None, help="Optional fixed map index (else random)")

    # A* knobs (match dataset_worker defaults)
    parser.add_argument("--inflate-radius", type=int, default=5)
    parser.add_argument("--clear-radius", type=int, default=3)
    parser.add_argument("--max-sample-tries", type=int, default=80)

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. If omitted, uses a time-based seed for true randomness.",
    )
    parser.add_argument("--K", type=int, default=64)
    parser.add_argument("--lookahead", type=int, default=32)
    parser.add_argument("--execute-steps", type=int, default=4)
    parser.add_argument("--replans", type=int, default=120)
    parser.add_argument("--local-map-size", type=int, default=64)

    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lambda", dest="lamb", type=float, default=5.0)

    parser.add_argument("--sample-stride", type=int, default=8, help="draw 1 candidate trajectory every stride")
    parser.add_argument("--save", type=str, default=None, help="Optional path to save mp4 (requires ffmpeg)")

    args = parser.parse_args()

    if args.seed is None:
        # time-based seed for randomness across runs
        args.seed = int(time.time_ns() & 0xFFFFFFFF)
    set_seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    # load policy via workspace checkpoint
    from diffusion_policy.workspace.train_diffusion_transformer_map_workspace import (
        TrainDiffusionTransformerMapWorkspace,
    )

    workspace = TrainDiffusionTransformerMapWorkspace.create_from_checkpoint(args.ckpt)
    policy = workspace.ema_model if getattr(workspace, "ema_model", None) is not None else workspace.model
    policy.eval()
    policy.to(args.device)

    # load map
    occ, map_name = load_occ_map_from_maps_train(args.maps_dir, rng=rng, index=args.map_index)

    # sample a feasible start/goal with inflated-map A*
    start_xy = None
    goal_xy = None
    global_path = None

    free_cells = np.argwhere(occ == 0)
    if free_cells.shape[0] < 2:
        raise RuntimeError(f"Map {map_name} has <2 free cells")

    for _ in range(int(args.max_sample_tries)):
        s = sample_free_cell(occ, rng)
        g = sample_free_cell(occ, rng)
        if s == g:
            continue

        plan_map = occ
        if int(args.inflate_radius) > 0:
            plan_map = inflate_obstacles(occ, int(args.inflate_radius))
            plan_map = restore_base_map_near_points(
                inflated_map=plan_map,
                base_map=occ,
                points_xy=[s, g],
                clear_radius_cells=int(args.clear_radius),
            )

        p = astar(plan_map, s, g)
        if len(p) >= 2:
            start_xy = np.asarray(s, dtype=np.float32)
            goal_xy = np.asarray(g, dtype=np.float32)
            global_path = np.asarray(p, dtype=np.float32)
            break

    if global_path is None:
        raise RuntimeError("Failed to find a start/goal pair with a valid inflated-map A* path")

    sim_cfg = SimulationConfig(
        K=int(args.K),
        local_map_size=int(args.local_map_size),
        lookahead=int(args.lookahead),
        execute_steps=int(args.execute_steps),
        replans=int(args.replans),
        alpha=float(args.alpha),
        beta=float(args.beta),
        lamb=float(args.lamb),
        sample_stride=int(args.sample_stride),
    )

    sim = Simulation(
        occ_map=occ,
        global_path_xy=global_path,
        policy=policy,
        device=args.device,
        cfg=sim_cfg,
        start_xy=start_xy,
        goal_xy=goal_xy,
    )

    # report for reproducibility
    map_index_str = "random" if args.map_index is None else str(int(args.map_index))
    print(
        f"seed={int(args.seed)} map_index={map_index_str} | "
        f"Loaded map {map_name} occ={occ.shape}, "
        f"start={tuple(start_xy.astype(int))}, goal={tuple(goal_xy.astype(int))}, path_len={len(global_path)}"
    )

    # plotting
    import matplotlib

    matplotlib.use("TkAgg" if args.save is None else "Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title("Diffusion-Guided MPPI (maps_train, local 64x64)")
    ax.imshow(sim.occ, cmap="gray", origin="upper", vmin=0, vmax=1)

    # global path (planned on inflated map)
    ax.plot(sim.global_path[:, 0], sim.global_path[:, 1], "c--", linewidth=1.2, alpha=0.8, label="A* global")

    # candidates
    n_draw = max(1, (sim_cfg.K + sim_cfg.sample_stride - 1) // sim_cfg.sample_stride)
    n_draw = min(n_draw, 8)
    cand_lines = []
    for _ in range(n_draw):
        (ln,) = ax.plot([], [], color="0.7", linewidth=1.0, alpha=0.7)
        cand_lines.append(ln)

    # fused
    (fused_line,) = ax.plot([], [], color="green", linewidth=2.5, alpha=0.95, label="MPPI fused")

    # robot and goals
    (robot_pt,) = ax.plot([], [], "bo", markersize=5, label="robot")
    (goal_pt,) = ax.plot([sim.goal[0]], [sim.goal[1]], "rx", markersize=8, label="global goal")
    (local_goal_pt,) = ax.plot([], [], "mo", markersize=5, label="local goal")

    # local window rectangle
    half = sim_cfg.local_map_size // 2
    rect = patches.Rectangle(
        (sim.pos[0] - half, sim.pos[1] - half),
        sim_cfg.local_map_size,
        sim_cfg.local_map_size,
        linewidth=1.5,
        edgecolor="yellow",
        facecolor="none",
        linestyle="--",
        alpha=0.8,
    )
    ax.add_patch(rect)

    h, w = sim.occ.shape
    ax.set_xlim(0, w - 1)
    ax.set_ylim(h - 1, 0)
    ax.legend(loc="upper right", fontsize=8)

    def _update(_frame_idx: int):
        done = sim.step_replan()

        if sim.last_candidates is not None:
            idxs = list(range(0, sim_cfg.K, sim_cfg.sample_stride))[: len(cand_lines)]
            for ln, k in zip(cand_lines, idxs):
                tr = sim.last_candidates[k]
                ln.set_data(tr[:, 0], tr[:, 1])

        if sim.last_fused is not None:
            fused_line.set_data(sim.last_fused[:, 0], sim.last_fused[:, 1])

        robot_pt.set_data([sim.pos[0]], [sim.pos[1]])
        local_goal_pt.set_data([sim.local_goal_abs[0]], [sim.local_goal_abs[1]])

        rect.set_xy((sim.pos[0] - half, sim.pos[1] - half))

        if done:
            ax.set_title("Diffusion-Guided MPPI (done)")

        artists = cand_lines + [fused_line, robot_pt, local_goal_pt, goal_pt, rect]
        return artists

    # blit=True is fast but can interact poorly with TkAgg if an exception occurs.
    anim = FuncAnimation(fig, _update, frames=sim_cfg.replans, interval=150, blit=False)

    if args.save is not None:
        out_path = os.path.abspath(args.save)
        anim.save(out_path, fps=6)
        print(f"Saved animation to {out_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
