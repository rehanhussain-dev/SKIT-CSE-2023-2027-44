
"""
Preliminary WOFOST-LSTM fusion architecture.

Satellite inputs:
    Normalized vegetation and temporal features.

Physical inputs:
    LAI, TAGP, TWLV, TWST, TWSO.

Biomass inputs and outputs use kg/ha.
LAI is dimensionless.

This architecture is experimental and does not
represent a validated crop yield prediction model.
"""

import torch
import torch.nn as nn

from .physics_loss import PHYSICAL_FEATURES


class PhysicsFusionLSTM(nn.Module):

    def __init__(
        self,
        satellite_input_size=3,
        satellite_hidden_size=16,
        physical_hidden_size=16,
        fusion_hidden_size=16,
    ):

        super().__init__()

        for name, value in {
            'satellite_input_size': satellite_input_size,
            'satellite_hidden_size': satellite_hidden_size,
            'physical_hidden_size': physical_hidden_size,
            'fusion_hidden_size': fusion_hidden_size,
        }.items():

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):

                raise ValueError(
                    f'{name} must be a positive integer.'
                )

        self.satellite_input_size = (
            satellite_input_size
        )

        self.physical_input_size = len(
            PHYSICAL_FEATURES
        )

        # Fixed numerical scales, not biological
        # limits or fitted normalization statistics.
        self.register_buffer(
            'physical_scale',
            torch.tensor([
                1.0,
                1000.0,
                1000.0,
                1000.0,
                1000.0,
            ])
        )

        # 1. Satellite temporal encoder.
        self.satellite_lstm = nn.LSTM(
            input_size=satellite_input_size,
            hidden_size=satellite_hidden_size,
            num_layers=1,
            batch_first=True,
        )

        # 2. Physical temporal encoder.
        # One extra feature represents observation
        # availability at each time step.
        self.physical_lstm = nn.LSTM(
            input_size=self.physical_input_size + 1,
            hidden_size=physical_hidden_size,
            num_layers=1,
            batch_first=True,
        )

        # 3. Feature fusion.
        self.fusion = nn.Sequential(
            nn.Linear(
                satellite_hidden_size
                + physical_hidden_size
                + 1,
                fusion_hidden_size,
            ),
            nn.ReLU(),
        )

        # 4. Empirical NDVI prediction head.
        self.ndvi_head = nn.Linear(
            fusion_hidden_size,
            1,
        )

        # 5. Physical state prediction head.
        self.physical_head = nn.Linear(
            fusion_hidden_size,
            self.physical_input_size,
        )

    def forward(
        self,
        satellite,
        physical,
        physical_mask,
    ):
        """
        satellite:
            Shape (batch, steps, satellite_input_size)

        physical:
            Shape (batch, steps, 5)

        physical_mask:
            Boolean tensor of shape (batch, steps)

        Returns:
            ndvi:
                Shape (batch,)

            physical:
                Shape (batch, 5), in physical units.

            physical_available:
                Shape (batch,), boolean.

        Only historical input observations should be
        passed to this method. Future targets must
        remain separate.
        """

        if not all(
            isinstance(x, torch.Tensor)
            for x in (
                satellite,
                physical,
                physical_mask,
            )
        ):
            raise TypeError(
                'All inputs must be tensors.'
            )

        if (
            satellite.ndim != 3
            or satellite.shape[-1]
            != self.satellite_input_size
            or satellite.shape[0] == 0
            or satellite.shape[1] == 0
        ):

            raise ValueError(
                'Invalid satellite input shape.'
            )

        expected_shape = (
            satellite.shape[0],
            satellite.shape[1],
            self.physical_input_size,
        )

        if physical.shape != expected_shape:

            raise ValueError(
                'Invalid physical input shape.'
            )

        if (
            physical_mask.shape
            != satellite.shape[:2]
        ):

            raise ValueError(
                'Invalid physical mask shape.'
            )

        if physical_mask.dtype != torch.bool:

            raise TypeError(
                'Physical mask must be boolean.'
            )

        if not (
            satellite.is_floating_point()
            and physical.is_floating_point()
        ):

            raise TypeError(
                'Model inputs must be floating point.'
            )

        if satellite.dtype != physical.dtype:

            raise ValueError(
                'Satellite and physical dtypes must match.'
            )

        if not (
            satellite.device
            == physical.device
            == physical_mask.device
        ):

            raise ValueError(
                'All inputs must share the same device.'
            )

        if not torch.isfinite(satellite).all():

            raise ValueError(
                'Non-finite satellite inputs.'
            )

        if not torch.isfinite(
            physical[physical_mask]
        ).all():

            raise ValueError(
                'Non-finite valid physical inputs.'
            )

        # Encode satellite observations.
        _, (sat_hidden, _) = (
            self.satellite_lstm(satellite)
        )

        satellite_features = sat_hidden[-1]

        # Mask missing physical observations before
        # scaling or processing them with the LSTM.
        safe_physical = torch.where(
            physical_mask.unsqueeze(-1),
            physical,
            torch.zeros_like(physical),
        )

        scaled_physical = (
            safe_physical
            / self.physical_scale
        )

        # Explicitly distinguish missing observations
        # from genuine zero-valued measurements.
        mask_feature = (
            physical_mask.unsqueeze(-1)
            .to(physical.dtype)
        )

        physical_sequence = torch.cat(
            [
                scaled_physical,
                mask_feature,
            ],
            dim=-1,
        )

        _, (phys_hidden, _) = (
            self.physical_lstm(
                physical_sequence
            )
        )

        physical_features = phys_hidden[-1]

        # Disable the physical representation
        # when an entire sequence is unavailable.
        physical_available = (
            physical_mask.any(dim=1)
        )

        physical_features = torch.where(
            physical_available.unsqueeze(-1),
            physical_features,
            torch.zeros_like(physical_features),
        )

        availability_feature = (
            physical_available.unsqueeze(-1)
            .to(satellite.dtype)
        )

        # Combine both representations.
        combined = torch.cat(
            [
                satellite_features,
                physical_features,
                availability_feature,
            ],
            dim=-1,
        )

        fused = self.fusion(combined)

        # NDVI is bounded within [-1, 1].
        ndvi_prediction = torch.tanh(
            self.ndvi_head(fused)
        ).squeeze(-1)

        # Convert physical predictions back into
        # their original physical units.
        # Physical violations will be penalized
        # by the physics-informed loss.
        physical_prediction = (
            self.physical_head(fused)
            * self.physical_scale
        )

        return {
            'ndvi': ndvi_prediction,
            'physical': physical_prediction,
            'physical_available': physical_available,
        }
