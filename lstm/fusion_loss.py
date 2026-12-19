
"""
Combined empirical and physics-informed loss
for the experimental WOFOST-LSTM fusion model.

NDVI targets use their original dimensionless values.

Physical targets:
    LAI, TAGP, TWLV, TWST, TWSO.

Biomass values must be in kg/ha.

Simulated physical targets are not measured crop yield.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .physics_loss import (
    PhysicsInformedLoss,
    PHYSICAL_FEATURES,
)


class FusionTrainingLoss(nn.Module):

    def __init__(
        self,
        physical_target_weight=1.0,
        physics_weight=1.0,
        biomass_scale=1000.0,
        lai_scale=1.0,
    ):

        super().__init__()

        for name, value in {
            'physical_target_weight':
                physical_target_weight,

            'physics_weight':
                physics_weight,

        }.items():

            if not math.isfinite(value) or value < 0:

                raise ValueError(
                    f'{name} must be finite '
                    'and nonnegative.'
                )

        self.physical_target_weight = float(
            physical_target_weight
        )

        self.physics_weight = float(
            physics_weight
        )

        self.physics = PhysicsInformedLoss(
            biomass_scale=biomass_scale,
            lai_scale=lai_scale,
        )

        self.register_buffer(
            'physical_scale',

            torch.tensor([
                lai_scale,
                biomass_scale,
                biomass_scale,
                biomass_scale,
                biomass_scale,
            ])
        )

    def forward(
        self,
        predictions,
        ndvi_target,
        physical_target=None,
        physical_target_mask=None,
    ):
        """
        predictions:
            Dictionary returned by PhysicsFusionLSTM.

        ndvi_target:
            Tensor of shape (batch,).

        physical_target:
            Optional tensor of shape (batch, 5).

        physical_target_mask:
            Boolean tensor of shape (batch,).

            True means the physical target is
            available and eligible for supervision.

        Physical targets must not be model inputs.

        Dataset partition eligibility must be
        enforced by the training pipeline.
        """

        ndvi = predictions['ndvi']

        physical = predictions['physical']

        if (
            ndvi.ndim != 1
            or ndvi.numel() == 0
        ):

            raise ValueError(
                'Invalid NDVI prediction shape.'
            )

        if physical.shape != (
            ndvi.shape[0],
            len(PHYSICAL_FEATURES),
        ):

            raise ValueError(
                'Invalid physical prediction shape.'
            )

        if not (
            ndvi.is_floating_point()
            and physical.is_floating_point()
        ):

            raise TypeError(
                'Predictions must be floating point.'
            )

        if (
            ndvi.device != physical.device
            or ndvi.dtype != physical.dtype
        ):

            raise ValueError(
                'Prediction device or dtype mismatch.'
            )

        if not (
            torch.isfinite(ndvi).all()
            and torch.isfinite(physical).all()
        ):

            raise ValueError(
                'Non-finite model predictions.'
            )

        # 1. Empirical NDVI supervision.

        if not isinstance(
            ndvi_target, torch.Tensor
        ):

            raise TypeError(
                'NDVI target must be a tensor.'
            )

        if ndvi_target.shape != ndvi.shape:

            raise ValueError(
                'NDVI target shape mismatch.'
            )

        if (
            ndvi_target.device != ndvi.device
            or ndvi_target.dtype != ndvi.dtype
        ):

            raise ValueError(
                'NDVI target device or dtype mismatch.'
            )

        if not torch.isfinite(ndvi_target).all():

            raise ValueError(
                'Non-finite NDVI targets.'
            )

        if torch.any(ndvi_target.abs() > 1):

            raise ValueError(
                'NDVI targets must be within [-1, 1].'
            )

        loss_ndvi = F.mse_loss(
            ndvi,
            ndvi_target,
        )

        # Safe defaults for batches without
        # eligible physical target observations.

        zero = ndvi.new_zeros(())

        loss_physical_target = zero

        physics_results = {
            'physics_loss': zero,
            'nonnegative_loss': zero,
            'biomass_balance_loss': zero,
            'storage_consistency_loss': zero,
        }

        valid_physical_count = 0

        # Physical targets and their validity mask
        # must be supplied together.

        if (
            (physical_target is None)
            != (physical_target_mask is None)
        ):

            raise ValueError(
                'Provide both physical targets '
                'and their validity mask.'
            )

        if physical_target is not None:

            if not (
                isinstance(
                    physical_target,
                    torch.Tensor
                )
                and isinstance(
                    physical_target_mask,
                    torch.Tensor
                )
            ):

                raise TypeError(
                    'Physical targets and masks '
                    'must be tensors.'
                )

            if physical_target.shape != physical.shape:

                raise ValueError(
                    'Physical target shape mismatch.'
                )

            if physical_target_mask.shape != ndvi.shape:

                raise ValueError(
                    'Physical target mask shape mismatch.'
                )

            if physical_target_mask.dtype != torch.bool:

                raise TypeError(
                    'Physical target mask must be boolean.'
                )

            if (
                physical_target.device
                != physical.device
                or physical_target_mask.device
                != physical.device
                or physical_target.dtype
                != physical.dtype
            ):

                raise ValueError(
                    'Physical target device or '
                    'dtype mismatch.'
                )

            valid_physical_count = int(
                physical_target_mask.sum().item()
            )

            if valid_physical_count > 0:

                selected_target = physical_target[
                    physical_target_mask
                ]

                selected_prediction = physical[
                    physical_target_mask
                ]

                if not torch.isfinite(
                    selected_target
                ).all():

                    raise ValueError(
                        'Non-finite valid physical targets.'
                    )

                if torch.any(selected_target < 0):

                    raise ValueError(
                        'Negative physical target values.'
                    )

                # 2. Scaled physical target loss.

                scale = self.physical_scale.to(
                    device=physical.device,
                    dtype=physical.dtype,
                )

                loss_physical_target = F.mse_loss(
                    selected_prediction / scale,
                    selected_target / scale,
                )

                # 3. Physics consistency loss.
                # Initially applied only to samples
                # with eligible physical supervision.

                physics_results = self.physics(
                    physical,
                    physical_target_mask,
                )

        # 4. Combined training objective.

        loss_total = (
            loss_ndvi

            + self.physical_target_weight
            * loss_physical_target

            + self.physics_weight
            * physics_results['physics_loss']
        )

        return {
            'total_loss': loss_total,

            'ndvi_loss': loss_ndvi,

            'physical_target_loss':
                loss_physical_target,

            **physics_results,

            'valid_physical_count':
                valid_physical_count,
        }
