from __future__ import annotations

import torch
from torch import Tensor, nn

from .cure_blocks import TinyUNetPrior, make_prior_block
from .cure_dynamics import (
    DCField,
    DegradUpdate,
    ImplicitPhysicsField,
    SAMLite,
)


class UnfoldingStep(nn.Module):
    def __init__(
        self,
        core: nn.Module,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        feature_kernel_size: int = 3,
        feature_block_type: str = "hinca",
        out_kernel_size: int = 3,
        degrad_update_hidden_dim: int = 32,
        degrad_update_kernel_size: int = 3,
        degrad_update_init_gate: float = 0.1,
        degrad_update_max_step: float | None = None,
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
        sam_feedback_dim: int = 64,
        sam_image_step_size: float = 1.0,
        sam_image_delta_bound: float | None = None,
    ):
        super().__init__()
        self.fx = make_prior_block(
            feature_block_type,
            image_channels,
            feat_dim,
            kernel_size=feature_kernel_size,
        )
        self.fy = make_prior_block(
            feature_block_type,
            image_channels,
            feat_dim,
            kernel_size=feature_kernel_size,
        )
        self.fg = make_prior_block(
            feature_block_type,
            image_channels,
            feat_dim,
            kernel_size=feature_kernel_size,
        )
        self.fsam = make_prior_block(
            feature_block_type,
            sam_feedback_dim,
            feat_dim,
            kernel_size=feature_kernel_size,
        )
        self.core = core
        self.sam_prior = TinyUNetPrior(
            channels=h_dim,
            init_scale=unet_prior_init_scale,
            depth=unet_prior_depth,
            max_scale=unet_prior_max_scale,
            delta_bound=unet_prior_delta_bound,
            block_type=unet_prior_block_type,
            condition_type=unet_prior_condition_type,
            d_dim=d_dim,
            sft_hidden_dim=unet_prior_sft_hidden_dim,
            sft_init_scale=unet_prior_sft_init_scale,
        )
        self.sam_lite = SAMLite(
            h_dim=h_dim,
            image_channels=image_channels,
            kernel_size=out_kernel_size,
            image_step_size=sam_image_step_size,
            image_delta_bound=sam_image_delta_bound,
        )

        dc_field_type = dc_field_type.lower()
        if dc_field_type == "explicit":
            self.dc_field = DCField()
        elif dc_field_type in {"implicit", "implicit_physics", "implicit_field"}:
            self.dc_field = ImplicitPhysicsField(
                image_channels=image_channels,
                d_dim=d_dim,
                hidden_dim=implicit_field_hidden_dim,
                kernel_size=implicit_field_kernel_size,
                init_correction_scale=implicit_field_init_scale,
            )
        else:
            raise ValueError(f"Unknown dc_field_type: {dc_field_type}")

        self.deg_update = DegradUpdate(
            image_channels=image_channels,
            d_dim=d_dim,
            hidden_dim=degrad_update_hidden_dim,
            kernel_size=degrad_update_kernel_size,
            init_gate=degrad_update_init_gate,
            max_step=degrad_update_max_step,
        )

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        d: Tensor,
        h: Tensor,
        sam_feedback: Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        if sam_feedback is None:
            sam_feedback = h.new_zeros(h.shape)

        g = self.dc_field(x, y, d)
        u = torch.cat(
            [self.fx(x), self.fy(y), self.fg(g), d, self.fsam(sam_feedback)],
            dim=1,
        )
        core_output = self.core(h, u, return_diagnostics=return_diagnostics)
        if return_diagnostics:
            h_next, update_features, diagnostics = core_output
        else:
            h_next, update_features = core_output
            diagnostics = {}
        update_features = self.sam_prior(update_features, d)
        next_feedback, x_next = self.sam_lite(update_features, x)
        d_next = self.deg_update(x_next, x, y, d)
        return x_next, d_next, h_next, g, next_feedback, diagnostics


__all__ = ["UnfoldingStep"]
