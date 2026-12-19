
"""
Differentiable physical consistency constraints for
WOFOST-LSTM fusion.

All biomass inputs must be expressed in kg/ha.
LAI is dimensionless.

These constraints enforce structural consistency,
not scientifically validated crop yield accuracy.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


PHYSICAL_FEATURES = (
    "LAI",
    "TAGP",
    "TWLV",
    "TWST",
    "TWSO",
)


class PhysicsInformedLoss(nn.Module):

    def __init__(
        self,
        biomass_scale=1000.0,
        lai_scale=1.0,
        nonnegative_weight=1.0,
        balance_weight=1.0,
        storage_weight=1.0,
    ):
        super().__init__()

        for name, value in {
            "biomass_scale": biomass_scale,
            "lai_scale": lai_scale,
        }.items():

            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{name} must be finite and positive."
                )

        for name, value in {
            "nonnegative_weight": nonnegative_weight,
            "balance_weight": balance_weight,
            "storage_weight": storage_weight,
        }.items():

            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"{name} must be finite and nonnegative."
                )

        self.biomass_scale = float(biomass_scale)
        self.lai_scale = float(lai_scale)

        self.nonnegative_weight = float(
            nonnegative_weight
        )

        self.balance_weight = float(balance_weight)
        self.storage_weight = float(storage_weight)

    def forward(self, predicted, valid_mask=None):
        """
        Parameters
        ----------
        predicted : torch.Tensor
            Shape: (..., 5)

            Feature order:
            LAI, TAGP, TWLV, TWST, TWSO

            Values must be in physical units,
            not standardized feature values.

        valid_mask : torch.Tensor, optional
            Boolean mask with shape predicted.shape[:-1].

            True identifies valid physical observations.

        Returns
        -------
        dict
            Differentiable total physics loss and
            individual constraint losses.
        """

        if not isinstance(predicted, torch.Tensor):
            raise TypeError(
                "predicted must be a torch.Tensor."
            )

        if not predicted.is_floating_point():
            raise TypeError(
                "predicted must be floating point."
            )

        if (
            predicted.ndim < 2
            or predicted.shape[-1] != len(PHYSICAL_FEATURES)
        ):
            raise ValueError(
                "Expected predicted shape (..., 5)."
            )

        # Exclude unavailable physical observations
        # without introducing fabricated values.
        if valid_mask is not None:

            if not isinstance(valid_mask, torch.Tensor):
                raise TypeError(
                    "valid_mask must be a torch.Tensor."
                )

            if valid_mask.dtype != torch.bool:
                raise TypeError(
                    "valid_mask must have boolean dtype."
                )

            if valid_mask.shape != predicted.shape[:-1]:
                raise ValueError(
                    "Invalid physical validity mask shape."
                )

            if valid_mask.device != predicted.device:
                raise ValueError(
                    "Mask and predictions must share a device."
                )

            valid = predicted[valid_mask]

        else:
            valid = predicted.reshape(
                -1, len(PHYSICAL_FEATURES)
            )

        if valid.shape[0] == 0:
            raise ValueError(
                "No valid physical observations."
            )

        if not torch.isfinite(valid).all():
            raise ValueError(
                "Non-finite valid physical predictions."
            )

        lai = valid[:, 0] / self.lai_scale

        tagp = valid[:, 1] / self.biomass_scale
        twlv = valid[:, 2] / self.biomass_scale
        twst = valid[:, 3] / self.biomass_scale
        twso = valid[:, 4] / self.biomass_scale

        # 1. Non-negativity constraint.
        physical_values = torch.stack(
            [lai, tagp, twlv, twst, twso],
            dim=-1,
        )

        loss_nonnegative = (
            F.relu(-physical_values)
            .square()
            .mean()
        )

        # 2. Above-ground biomass partitioning.
        biomass_residual = (
            tagp - twlv - twst - twso
        )

        loss_balance = (
            biomass_residual.square().mean()
        )

        # 3. Storage-organ biomass consistency.
        loss_storage = (
            F.relu(twso - tagp)
            .square()
            .mean()
        )

        # Weighted combined physics loss.
        loss_physics = (
            self.nonnegative_weight
            * loss_nonnegative
            + self.balance_weight
            * loss_balance
            + self.storage_weight
            * loss_storage
        )

        return {
            "physics_loss": loss_physics,
            "nonnegative_loss": loss_nonnegative,
            "biomass_balance_loss": loss_balance,
            "storage_consistency_loss": loss_storage,
        }
