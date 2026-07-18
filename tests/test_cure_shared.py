from __future__ import annotations

import math
import unittest

import torch

from models.cure import CURE


def build_tiny_cure(shared_stage: bool) -> CURE:
    return CURE(
        stages=2,
        shared_stage=shared_stage,
        image_channels=3,
        d_dim=4,
        feat_dim=4,
        h_dim=8,
        feature_block_type="conv",
        dc_field_type="implicit",
        implicit_field_hidden_dim=4,
        unet_prior_depth=1,
        unet_prior_block_type="conv",
        ssm_min_decay_rate=0.5,
        ssm_delta_min=0.2,
        ssm_delta_max=1.0,
        ssm_readout_bound=2.0,
        degrad_update_max_step=0.2,
        sam_image_step_size=0.5,
        sam_image_delta_bound=1.0,
    )


class SharedCURETests(unittest.TestCase):
    def test_shared_stage_supports_depth_extrapolation(self) -> None:
        model = build_tiny_cure(shared_stage=True)
        image = torch.rand(1, 3, 16, 16)
        output = model(image, num_steps=4, return_diagnostics=True)

        self.assertEqual(len(model.steps), 1)
        self.assertEqual(len(output["trajectory"]), 5)
        self.assertEqual(len(output["hidden_trajectory"]), 5)
        self.assertEqual(output["pred"].shape, image.shape)

    def test_hidden_contraction_bound_matches_parameter_floors(self) -> None:
        model = build_tiny_cure(shared_stage=True)
        self.assertAlmostEqual(model.hidden_contraction_bound, math.exp(-0.5 * 0.2))
        self.assertAlmostEqual(model.hidden_input_gain_bound, 1.0)
        self.assertLess(model.hidden_contraction_bound, 1.0)

    def test_transition_state_contains_all_recurrent_blocks(self) -> None:
        model = build_tiny_cure(shared_stage=True)
        image = torch.rand(1, 3, 16, 16)
        state = model.initialize_state(image)
        next_state, field, diagnostics = model.transition_state(
            state,
            image,
            return_diagnostics=True,
        )

        self.assertEqual(set(next_state), {"x", "d", "h", "sam_feedback"})
        self.assertEqual(field.shape, image.shape)
        self.assertIn("a_bar_max", diagnostics)
        self.assertLessEqual(float(diagnostics["a_bar_max"]), 1.0)

    def test_unshared_stage_rejects_extrapolation(self) -> None:
        model = build_tiny_cure(shared_stage=False)
        image = torch.rand(1, 3, 16, 16)
        with self.assertRaisesRegex(ValueError, "cannot run"):
            model(image, num_steps=3)


if __name__ == "__main__":
    unittest.main()
