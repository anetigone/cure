from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from .cure_blocks import (
    ChannelAttention,
    ConvBlock,
    DegradationSFT,
    HINCAConvBlock,
    TinyUNetPrior,
    make_prior_block,
)
from .cure_dynamics import (
    DCField,
    DegradEncoder,
    DegradUpdate,
    ExpSSMBlock,
    ImplicitPhysicsField,
    SAMLite,
)
from .cure_stage import UnfoldingStep


class _RestorationBase(nn.Module):
    def __init__(
        self,
        steps: nn.ModuleList,
        stages: int = 3,
        image_channels: int = 3,
        d_dim: int = 16,
        h_dim: int = 64,
        encoder_hidden_dim: int = 32,
        encoder_kernel_size: int = 3,
        init_hidden_dim: int = 32,
        init_kernel_size: int = 3,
        return_dict: bool = True,
        shared_stage: bool = False,
    ):
        super().__init__()
        self.return_dict = return_dict
        self.stages = int(stages)
        self.shared_stage = bool(shared_stage)
        self.d_enc = DegradEncoder(
            image_channels=image_channels,
            d_dim=d_dim,
            hidden_dim=encoder_hidden_dim,
            kernel_size=encoder_kernel_size,
        )
        init_padding = init_kernel_size // 2
        self.h_init = nn.Sequential(
            nn.Conv2d(
                image_channels,
                init_hidden_dim,
                init_kernel_size,
                padding=init_padding,
            ),
            nn.GELU(),
            nn.Conv2d(
                init_hidden_dim,
                h_dim,
                init_kernel_size,
                padding=init_padding,
            ),
        )
        expected_steps = 1 if self.shared_stage else self.stages
        if len(steps) != expected_steps:
            raise ValueError(
                f"Expected {expected_steps} stored step(s) for "
                f"shared_stage={self.shared_stage}, got {len(steps)}."
            )
        self.steps = steps

    @property
    def hidden_contraction_bound(self) -> float:
        bounds = [float(step.core.hidden_contraction_bound) for step in self.steps]
        return max(bounds, default=1.0)

    @property
    def hidden_input_gain_bound(self) -> float:
        bounds = [float(step.core.hidden_input_gain_bound) for step in self.steps]
        return max(bounds, default=float("inf"))

    def initialize_state(self, y: Tensor) -> dict[str, Tensor]:
        """Create the complete recurrent state used by the shared transition."""
        h = self.h_init(y)
        return {
            "x": y.clone(),
            "d": self.d_enc(y),
            "h": h,
            "sam_feedback": torch.zeros_like(h),
        }

    def _num_steps(self, num_steps: int | None) -> int:
        resolved = self.stages if num_steps is None else int(num_steps)
        if resolved < 0:
            raise ValueError(f"num_steps must be non-negative, got {resolved}.")
        if not self.shared_stage and resolved > self.stages:
            raise ValueError(
                f"An unshared {self.stages}-stage model cannot run {resolved} steps. "
                "Use shared_stage=True for depth extrapolation."
            )
        return resolved

    def transition_state(
        self,
        state: dict[str, Tensor],
        y: Tensor,
        stage_index: int = 0,
        return_diagnostics: bool = False,
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor]]:
        """Apply one optimization-time transition to an explicit recurrent state."""
        if self.shared_stage:
            step = self.steps[0]
        else:
            if not 0 <= stage_index < self.stages:
                raise IndexError(
                    f"stage_index={stage_index} is outside [0, {self.stages})."
                )
            step = self.steps[stage_index]

        x, d, h, g, sam_feedback, diagnostics = step(
            state["x"],
            y,
            state["d"],
            state["h"],
            state.get("sam_feedback"),
            return_diagnostics=return_diagnostics,
        )
        next_state = {
            "x": x,
            "d": d,
            "h": h,
            "sam_feedback": sam_feedback,
        }
        return next_state, g, diagnostics

    def forward(
        self,
        y: Tensor,
        return_traj: bool = False,
        num_steps: int | None = None,
        return_diagnostics: bool = False,
        initial_state: dict[str, Tensor] | None = None,
    ) -> Tensor | tuple[Tensor, list[Tensor]] | dict[str, Any]:
        steps_to_run = self._num_steps(num_steps)
        state = self.initialize_state(y) if initial_state is None else initial_state
        trajectory = [state["x"]]
        dc_fields = []
        hidden_trajectory = [state["h"]] if return_diagnostics else []
        degradation_trajectory = [state["d"]] if return_diagnostics else []
        feedback_trajectory = [state["sam_feedback"]] if return_diagnostics else []
        ssm_diagnostics = []

        for stage_index in range(steps_to_run):
            state, g, diagnostics = self.transition_state(
                state,
                y,
                stage_index=stage_index,
                return_diagnostics=return_diagnostics,
            )
            trajectory.append(state["x"])
            dc_fields.append(g)
            if return_diagnostics:
                hidden_trajectory.append(state["h"])
                degradation_trajectory.append(state["d"])
                feedback_trajectory.append(state["sam_feedback"])
                ssm_diagnostics.append(diagnostics)

        if self.return_dict:
            output = {
                "pred": state["x"],
                "trajectory": trajectory,
                "dc_fields": dc_fields,
            }
            if return_diagnostics:
                output.update(
                    {
                        "hidden_trajectory": hidden_trajectory,
                        "degradation_trajectory": degradation_trajectory,
                        "feedback_trajectory": feedback_trajectory,
                        "ssm_diagnostics": ssm_diagnostics,
                        "hidden_contraction_bound": self.hidden_contraction_bound,
                        "hidden_input_gain_bound": self.hidden_input_gain_bound,
                    }
                )
            return output
        if return_traj:
            return state["x"], trajectory
        return state["x"]


class CURE(_RestorationBase):
    """Contextual unfolding with an optimization-time exponential SSM."""

    def __init__(
        self,
        stages: int = 3,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        ssm_kernel_size: int = 3,
        ssm_min_decay_rate: float = 0.0,
        ssm_delta_min: float = 0.0,
        ssm_delta_max: float | None = None,
        ssm_readout_bound: float | None = None,
        feature_block_type: str = "hinca",
        dc_field_type: str = "explicit",
        implicit_field_hidden_dim: int = 32,
        implicit_field_kernel_size: int = 3,
        implicit_field_init_scale: float = 0.1,
        unet_prior_init_scale: float = 0.1,
        unet_prior_depth: int = 1,
        unet_prior_max_scale: float = 0.25,
        unet_prior_delta_bound: float = 1.0,
        unet_prior_block_type: str = "conv",
        unet_prior_condition_type: str = "none",
        unet_prior_sft_hidden_dim: int | None = None,
        unet_prior_sft_init_scale: float = 0.1,
        degrad_update_max_step: float | None = None,
        sam_image_step_size: float = 1.0,
        sam_image_delta_bound: float | None = None,
        shared_stage: bool = False,
        return_dict: bool = True,
    ):
        u_dim = feat_dim * 4 + d_dim
        stored_steps = 1 if shared_stage else stages
        steps = nn.ModuleList(
            [
                UnfoldingStep(
                    core=ExpSSMBlock(
                        h_dim=h_dim,
                        u_dim=u_dim,
                        kernel_size=ssm_kernel_size,
                        min_decay_rate=ssm_min_decay_rate,
                        delta_min=ssm_delta_min,
                        delta_max=ssm_delta_max,
                        readout_bound=ssm_readout_bound,
                    ),
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    feature_block_type=feature_block_type,
                    dc_field_type=dc_field_type,
                    implicit_field_hidden_dim=implicit_field_hidden_dim,
                    implicit_field_kernel_size=implicit_field_kernel_size,
                    implicit_field_init_scale=implicit_field_init_scale,
                    degrad_update_max_step=degrad_update_max_step,
                    sam_feedback_dim=h_dim,
                    sam_image_step_size=sam_image_step_size,
                    sam_image_delta_bound=sam_image_delta_bound,
                    unet_prior_init_scale=unet_prior_init_scale,
                    unet_prior_depth=unet_prior_depth,
                    unet_prior_max_scale=unet_prior_max_scale,
                    unet_prior_delta_bound=unet_prior_delta_bound,
                    unet_prior_block_type=unet_prior_block_type,
                    unet_prior_condition_type=unet_prior_condition_type,
                    unet_prior_sft_hidden_dim=unet_prior_sft_hidden_dim,
                    unet_prior_sft_init_scale=unet_prior_sft_init_scale,
                )
                for _ in range(stored_steps)
            ]
        )
        super().__init__(
            steps=steps,
            stages=stages,
            image_channels=image_channels,
            d_dim=d_dim,
            h_dim=h_dim,
            return_dict=return_dict,
            shared_stage=shared_stage,
        )


__all__ = [
    "CURE",
    "ChannelAttention",
    "ConvBlock",
    "DCField",
    "DegradEncoder",
    "DegradUpdate",
    "DegradationSFT",
    "ExpSSMBlock",
    "HINCAConvBlock",
    "ImplicitPhysicsField",
    "SAMLite",
    "TinyUNetPrior",
    "UnfoldingStep",
    "make_prior_block",
]
