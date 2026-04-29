import argparse
import math
import os
import random
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def astar(occ_map: np.ndarray, start_xy: Tuple[int, int], goal_xy: Tuple[int, int]):
    """A* on a 2D occupancy grid.

    occ_map: (H,W) uint8, 0=free, 1=obstacle
    start_xy/goal_xy: (x,y)
    """

    import heapq

    h, w = occ_map.shape

    def in_bounds(x, y):
        return 0 <= x < w and 0 <= y < h

    def is_free(x, y):
        return occ_map[y, x] == 0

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

            # prevent diagonal corner cutting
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


def _infer_occ_from_img(img: np.ndarray, invert: bool = False) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image, got {img.shape}")

    if invert:
        img = 255 - img

    unique = np.unique(img)

    # Common cases:
    # - 0/1 occupancy
    # - 0/255 occupancy (unknown meaning)
    if unique.max() <= 1:
        occ = (img > 0).astype(np.uint8)
        return occ

    # heuristic: if most pixels are bright, treat 0 as obstacle; else treat nonzero as obstacle
    mean_val = float(img.mean())
    if mean_val > 127:
        occ = (img == 0).astype(np.uint8)
    else:
        occ = (img > 0).astype(np.uint8)

    return occ


def load_map_from_zarr(zarr_path: str, index: int = 0, invert: bool = False) -> np.ndarray:
    import zarr

    root = zarr.open(zarr_path, mode="r")
    img = root["data/img"][int(index)]
    occ = _infer_occ_from_img(img, invert=invert)
    if occ.shape != (64, 64):
        raise ValueError(f"Expected 64x64 map, got {occ.shape} from {zarr_path}")
    return occ


def make_random_map(size: int = 64, obstacle_prob: float = 0.18, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    occ = (rng.random((size, size)) < obstacle_prob).astype(np.uint8)
    # boundary walls
    occ[0, :] = 1
    occ[-1, :] = 1
    occ[:, 0] = 1
    occ[:, -1] = 1

    # carve a few corridors
    for _ in range(6):
        y = rng.integers(1, size - 1)
        occ[y, 1:-1] = 0
    for _ in range(6):
        x = rng.integers(1, size - 1)
        occ[1:-1, x] = 0

    return occ


def sample_free_cell(occ: np.ndarray, rng: np.random.Generator) -> Tuple[int, int]:
    free = np.argwhere(occ == 0)
    if len(free) == 0:
        raise RuntimeError("Map has no free cells")
    y, x = free[rng.integers(0, len(free))]
    return int(x), int(y)


def closest_path_index(path_xy: np.ndarray, pos_xy: np.ndarray) -> int:
    # path_xy: (N,2), pos_xy: (2,)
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
    local_goal_xy: np.ndarray,
    alpha: float,
    beta: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized cost computation.

    actions_k_t_2: (K,T,2) relative deltas in cell coordinates.

    Returns:
      J: (K,)
      traj_xy: (K,T+1,2) absolute
      coll_mask: (K,T+1) bool
    """

    occ = occ.astype(np.uint8)
    h, w = occ.shape

    K, T, _ = actions_k_t_2.shape

    # build absolute trajectories
    traj = np.zeros((K, T + 1, 2), dtype=np.float32)
    traj[:, 0, :] = pos0_xy[None, :]
    traj[:, 1:, :] = pos0_xy[None, None, :] + np.cumsum(actions_k_t_2.astype(np.float32), axis=1)

    # collision mask
    xy = np.rint(traj).astype(np.int32)
    x = xy[..., 0]
    y = xy[..., 1]
    inb = (x >= 0) & (x < w) & (y >= 0) & (y < h)

    coll = np.ones((K, T + 1), dtype=bool)
    coll[inb] = occ[y[inb], x[inb]] > 0

    # collision cost: count collisions across the horizon
    coll_cost = coll.sum(axis=1).astype(np.float32)

    # goal cost: distance between final point and local_goal
    final_xy = traj[:, -1, :]
    goal_cost = np.linalg.norm(final_xy - local_goal_xy[None, :], axis=1).astype(np.float32)

    J = alpha * coll_cost + beta * goal_cost
    return J, traj, coll


def softmax_weights(costs: np.ndarray, lamb: float) -> np.ndarray:
    costs = costs.astype(np.float32)
    lam = float(lamb)
    if lam <= 0:
        raise ValueError(f"lambda must be >0, got {lamb}")

    # numerical stability
    c0 = costs.min()
    w = np.exp(-(costs - c0) / lam)
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        # fallback: uniform
        return np.ones_like(w) / float(len(w))
    return w / s


@dataclass
class SimulationConfig:
    K: int = 64
    T: int = 32
    lookahead: int = 12
    execute_steps: int = 4
    replans: int = 50
    alpha: float = 5.0
    beta: float = 1.0
    lamb: float = 5.0
    sample_stride: int = 8


class Simulation:
    def __init__(
        self,
        occ_map: np.ndarray,
        policy,
        device: str,
        cfg: SimulationConfig,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
    ):
        self.occ = occ_map.astype(np.uint8)
        self.policy = policy
        self.device = device
        self.cfg = cfg

        self.pos = start_xy.astype(np.float32)
        self.goal = goal_xy.astype(np.float32)

        path = astar(self.occ, (int(start_xy[0]), int(start_xy[1])), (int(goal_xy[0]), int(goal_xy[1])))
        if len(path) < 2:
            raise RuntimeError("A* failed to find a path on this map")
        self.global_path = np.asarray(path, dtype=np.float32)  # (N,2)

        self.local_goal = self.global_path[min(cfg.lookahead, len(self.global_path) - 1)].copy()

        self.last_candidates = None
        self.last_fused = None

    def _build_obs(self) -> dict:
        # policy expects obs dict with keys: image, agent_pos
        To = int(getattr(self.policy, "n_obs_steps", 2))
        img = (self.occ.astype(np.float32))[None, None, :, :]  # (1,1,H,W)
        img = np.repeat(img, To, axis=0)  # (To,1,H,W)
        img = img[None, :, :, :, :]  # (B,To,1,H,W)

        pos = np.repeat(self.pos[None, :], To, axis=0)  # (To,2)
        pos = pos[None, :, :]  # (B,To,2)

        obs = {
            "image": torch.from_numpy(img).to(self.device),
            "agent_pos": torch.from_numpy(pos.astype(np.float32)).to(self.device),
        }
        return obs

    def _compute_local_goal(self):
        idx = closest_path_index(self.global_path, self.pos)
        idx2 = min(idx + self.cfg.lookahead, len(self.global_path) - 1)
        self.local_goal = self.global_path[idx2].copy()

    def step_replan(self):
        self._compute_local_goal()

        obs = self._build_obs()

        with torch.no_grad():
            result = self.policy.predict_action(obs, n_samples=self.cfg.K)

        # result['action_pred'] is (B,K,T,2) when K>1
        action_pred = result["action_pred"].detach().cpu().numpy()
        if action_pred.ndim == 4:
            # (B,T,2) if K==1
            action_pred = action_pred[:, None, :, :]
        actions_k_t_2 = action_pred[0]  # (K,T,2)

        costs, traj_k, coll = compute_mppi_costs(
            occ=self.occ,
            pos0_xy=self.pos,
            actions_k_t_2=actions_k_t_2,
            local_goal_xy=self.local_goal,
            alpha=self.cfg.alpha,
            beta=self.cfg.beta,
        )

        w = softmax_weights(costs, self.cfg.lamb)  # (K,)

        fused = np.sum(traj_k * w[:, None, None], axis=0)  # (T+1,2)
        self.last_candidates = traj_k
        self.last_fused = fused

        # execute a few steps along fused trajectory
        step_idx = min(self.cfg.execute_steps, fused.shape[0] - 1)
        new_pos = fused[step_idx]
        new_pos = project_to_free(self.occ, new_pos, max_r=3)
        self.pos = new_pos

        done = np.linalg.norm(self.pos - self.goal) < 1.5
        return done


def main():
    parser = argparse.ArgumentParser(description="Test Diffusion-Guided MPPI local planning on 64x64 occupancy maps")
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to a workspace checkpoint, e.g. runs/.../checkpoints/latest.ckpt",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--zarr", type=str, default=None, help="Optional zarr path to load a 64x64 map from data/img")
    parser.add_argument("--zarr-index", type=int, default=0)
    parser.add_argument("--invert-map", action="store_true")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--K", type=int, default=64)
    parser.add_argument("--T", type=int, default=32)
    parser.add_argument("--lookahead", type=int, default=12)
    parser.add_argument("--execute-steps", type=int, default=4)
    parser.add_argument("--replans", type=int, default=60)

    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lambda", dest="lamb", type=float, default=5.0)

    parser.add_argument("--sample-stride", type=int, default=8, help="draw 1 candidate trajectory every stride")
    parser.add_argument("--save", type=str, default=None, help="Optional path to save mp4 (requires ffmpeg)")

    args = parser.parse_args()

    set_seed(args.seed)

    # load policy via workspace checkpoint
    from diffusion_policy.workspace.train_diffusion_transformer_map_workspace import TrainDiffusionTransformerMapWorkspace

    workspace = TrainDiffusionTransformerMapWorkspace.create_from_checkpoint(args.ckpt)
    policy = workspace.ema_model if getattr(workspace, "ema_model", None) is not None else workspace.model
    policy.eval()
    policy.to(args.device)

    # build map
    if args.zarr is not None:
        occ = load_map_from_zarr(args.zarr, index=args.zarr_index, invert=args.invert_map)
    else:
        occ = make_random_map(seed=args.seed)

    rng = np.random.default_rng(args.seed)

    # sample a feasible start/goal with a valid A* path
    start_xy = None
    goal_xy = None
    global_path = None
    for _ in range(200):
        s = sample_free_cell(occ, rng)
        g = sample_free_cell(occ, rng)
        if s == g:
            continue
        p = astar(occ, s, g)
        if len(p) >= 2:
            start_xy = np.asarray(s, dtype=np.float32)
            goal_xy = np.asarray(g, dtype=np.float32)
            global_path = np.asarray(p, dtype=np.float32)
            break

    if global_path is None:
        raise RuntimeError("Failed to find a start/goal pair with a valid A* path")

    sim_cfg = SimulationConfig(
        K=int(args.K),
        T=int(args.T),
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
        policy=policy,
        device=args.device,
        cfg=sim_cfg,
        start_xy=start_xy,
        goal_xy=goal_xy,
    )

    # plotting
    import matplotlib
    matplotlib.use("TkAgg" if args.save is None else "Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_title("Diffusion-Guided MPPI (local planning)")
    ax.imshow(sim.occ, cmap="gray", origin="upper", vmin=0, vmax=1)

    # global path
    ax.plot(sim.global_path[:, 0], sim.global_path[:, 1], "c--", linewidth=1.2, alpha=0.8, label="A* global")

    # candidate lines
    n_draw = max(1, (sim_cfg.K + sim_cfg.sample_stride - 1) // sim_cfg.sample_stride)
    n_draw = min(n_draw, 8)
    cand_lines = []
    for _ in range(n_draw):
        (ln,) = ax.plot([], [], color="0.7", linewidth=1.0, alpha=0.7)
        cand_lines.append(ln)

    # fused line
    (fused_line,) = ax.plot([], [], color="green", linewidth=2.5, alpha=0.95, label="MPPI fused")

    # robot and goals
    (robot_pt,) = ax.plot([], [], "bo", markersize=6, label="robot")
    (goal_pt,) = ax.plot([sim.goal[0]], [sim.goal[1]], "rx", markersize=8, label="global goal")
    (local_goal_pt,) = ax.plot([], [], "mo", markersize=6, label="local goal")

    ax.set_xlim(0, 63)
    ax.set_ylim(63, 0)
    ax.legend(loc="upper right", fontsize=8)

    def _update(_frame_idx: int):
        done = sim.step_replan()

        # update candidates
        if sim.last_candidates is not None:
            idxs = list(range(0, sim_cfg.K, sim_cfg.sample_stride))[: len(cand_lines)]
            for ln, k in zip(cand_lines, idxs):
                tr = sim.last_candidates[k]
                ln.set_data(tr[:, 0], tr[:, 1])

        # update fused
        if sim.last_fused is not None:
            fused_line.set_data(sim.last_fused[:, 0], sim.last_fused[:, 1])

        # update robot/local goal
        robot_pt.set_data([sim.pos[0]], [sim.pos[1]])
        local_goal_pt.set_data([sim.local_goal[0]], [sim.local_goal[1]])

        if done:
            ax.set_title("Diffusion-Guided MPPI (done)")

        artists = cand_lines + [fused_line, robot_pt, local_goal_pt, goal_pt]
        return artists

    anim = FuncAnimation(fig, _update, frames=sim_cfg.replans, interval=150, blit=True)

    if args.save is not None:
        out_path = os.path.abspath(args.save)
        anim.save(out_path, fps=6)
        print(f"Saved animation to {out_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
