from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.diffusion.transformer_for_diffusion import TransformerForDiffusion
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.common.pytorch_util import dict_apply, replace_submodules


class DiffusionTransformerMapPolicy(BaseImagePolicy):
    """Continuous-action diffusion transformer policy for map-based local proposals.

    Expects dataset observations:
      - obs.image: (B, T, C, H, W) float in [0,1]
      - obs.agent_pos: (B, T, 2)
    And actions:
      - action: (B, T, 2) continuous (dx, dy)
    """

    def __init__(
        self,
        shape_meta: dict,
        noise_scheduler: DDPMScheduler,
        map_encoder: nn.Module,
        # task params
        horizon,
        n_action_steps,
        n_obs_steps,
        num_inference_steps=None,
        # image
        obs_encoder_group_norm=True,
        # arch
        n_layer=8,
        n_cond_layers=0,
        n_head=4,
        n_emb=256,
        p_drop_emb=0.0,
        p_drop_attn=0.3,
        causal_attn=True,
        time_as_cond=True,
        obs_as_cond=True,
        pred_action_steps_only=False,
        # inference
        inference_n_samples: int = 1,
        # parameters passed to scheduler.step
        **kwargs,
    ):
        super().__init__()

        # parse shape_meta
        action_shape = shape_meta["action"]["shape"]
        assert len(action_shape) == 1
        action_dim = int(action_shape[0])

        # feature dims
        map_feature_dim = int(getattr(map_encoder, "output_channels"))
        state_feature_dim = int(shape_meta["obs"]["agent_pos"]["shape"][0])
        obs_feature_dim = map_feature_dim + state_feature_dim

        if obs_encoder_group_norm:
            # replace any BatchNorm2d with GroupNorm for EMA stability
            replace_submodules(
                root_module=map_encoder,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=max(1, x.num_features // 16),
                    num_channels=x.num_features,
                ),
            )

        input_dim = action_dim if obs_as_cond else (obs_feature_dim + action_dim)
        output_dim = input_dim
        cond_dim = obs_feature_dim if obs_as_cond else 0

        model = TransformerForDiffusion(
            input_dim=input_dim,
            output_dim=output_dim,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            cond_dim=cond_dim,
            n_layer=n_layer,
            n_head=n_head,
            n_emb=n_emb,
            p_drop_emb=p_drop_emb,
            p_drop_attn=p_drop_attn,
            causal_attn=causal_attn,
            time_as_cond=time_as_cond,
            obs_as_cond=obs_as_cond,
            n_cond_layers=n_cond_layers,
        )

        self.map_encoder = map_encoder
        self.model = model
        self.parallel_map_encoder = nn.DataParallel(map_encoder)
        self.parallel_model = nn.DataParallel(model)

        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if (obs_as_cond) else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False,
        )

        self.normalizer = LinearNormalizer()
        self.horizon = int(horizon)
        self.obs_feature_dim = int(obs_feature_dim)
        self.action_dim = int(action_dim)
        self.n_action_steps = int(n_action_steps)
        self.n_obs_steps = int(n_obs_steps)
        self.obs_as_cond = bool(obs_as_cond)
        self.pred_action_steps_only = bool(pred_action_steps_only)
        self.inference_n_samples = int(inference_n_samples)
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = int(num_inference_steps)

    # ========= inference ==========
    def conditional_sample(self, condition_data, condition_mask, cond=None, generator=None, **kwargs):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator,
        )

        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]
            model_output = model(trajectory, t, cond)
            trajectory = scheduler.step(model_output, t, trajectory, generator=generator, **kwargs).prev_sample

        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        n_samples: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        assert "past_action" not in obs_dict

        if n_samples is None:
            n_samples = self.inference_n_samples

        k = int(n_samples)
        if k <= 0:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")

        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, _ = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        To = self.n_obs_steps

        device = self.device
        dtype = self.dtype

        cond = None
        cond_data = None
        cond_mask = None

        if self.obs_as_cond:
            this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            map_features = self.map_encoder(this_nobs["image"]).reshape(B, To, -1)
            state_features = this_nobs["agent_pos"].reshape(B, To, -1)
            cond = torch.cat([map_features, state_features], dim=-1)
            if k > 1:
                cond = cond.repeat_interleave(k, dim=0)

            shape = (B * k, T, Da)
            if self.pred_action_steps_only:
                shape = (B * k, self.n_action_steps, Da)
            cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            map_features = self.map_encoder(this_nobs["image"]).reshape(B, To, -1)
            state_features = this_nobs["agent_pos"].reshape(B, To, -1)
            nobs_features = torch.cat([map_features, state_features], dim=-1)
            if k > 1:
                nobs_features = nobs_features.repeat_interleave(k, dim=0)

            shape = (B * k, T, Da + self.obs_feature_dim)
            cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:, :To, Da:] = nobs_features
            cond_mask[:, :To, Da:] = True

        nsample = self.conditional_sample(
            cond_data,
            cond_mask,
            cond=cond,
            generator=generator,
            **self.kwargs,
        )

        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer["action"].unnormalize(naction_pred)

        if self.pred_action_steps_only:
            action = action_pred
        else:
            start = To - 1
            end = start + self.n_action_steps
            action = action_pred[:, start:end]

        if k > 1:
            # reshape to (B, K, ...)
            action_pred = action_pred.reshape(B, k, *action_pred.shape[1:])
            action = action.reshape(B, k, *action.shape[1:])
        else:
            # keep backward-compatible shapes: (B, T, Da) and (B, Ta, Da)
            pass

        return {"action": action, "action_pred": action_pred}

    # ========= training ==========
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def get_optimizer(
        self,
        transformer_weight_decay: float,
        obs_encoder_weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float],
    ) -> torch.optim.Optimizer:
        optim_groups = self.model.get_optim_groups(weight_decay=transformer_weight_decay)
        optim_groups.append({"params": self.map_encoder.parameters(), "weight_decay": obs_encoder_weight_decay})
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
        return optimizer

    def compute_loss(self, batch):
        assert "valid_mask" not in batch

        nactions = self.normalizer["action"].normalize(batch["action"])
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]
        To = self.n_obs_steps

        nobs = self.normalizer.normalize(batch["obs"])

        cond = None
        trajectory = nactions
        if self.obs_as_cond:
            this_nobs = dict_apply(nobs, lambda x: x[:, : self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            map_features = self.parallel_map_encoder(this_nobs["image"]).reshape(batch_size, To, -1)
            state_features = this_nobs["agent_pos"].reshape(batch_size, To, -1)
            cond = torch.cat([map_features, state_features], dim=-1)
            if self.pred_action_steps_only:
                start = To - 1
                end = start + self.n_action_steps
                trajectory = nactions[:, start:end]
        else:
            this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
            map_features = self.parallel_map_encoder(this_nobs["image"]).reshape(batch_size, horizon, -1)
            state_features = this_nobs["agent_pos"].reshape(batch_size, horizon, -1)
            nobs_features = torch.cat([map_features, state_features], dim=-1)
            trajectory = torch.cat([nactions, nobs_features], dim=-1).detach()

        if self.pred_action_steps_only:
            condition_mask = torch.zeros_like(trajectory, dtype=torch.bool)
        else:
            condition_mask = self.mask_generator(trajectory.shape)

        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bsz,),
            device=trajectory.device,
        ).long()

        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)

        # apply conditioning
        noisy_trajectory[condition_mask] = trajectory[condition_mask]

        pred = self.parallel_model(noisy_trajectory, timesteps, cond)

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction="none")
        loss_mask = ~condition_mask
        loss = loss * loss_mask
        loss = loss.mean()
        return loss
