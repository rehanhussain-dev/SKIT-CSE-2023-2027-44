
"""
Structurally constrained WOFOST-LSTM fusion model.

Enforces:
    LAI >= 0
    TWLV >= 0
    TWST >= 0
    TWSO >= 0
    TAGP = TWLV + TWST + TWSO
    TWSO <= TAGP

Biomass conservation holds within floating-point precision.

These constraints do not establish biological calibration
or validated crop yield prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fusion_model import PhysicsFusionLSTM
from .physics_loss import PHYSICAL_FEATURES


class ConstrainedPhysicalHead(nn.Module):

    """
    Predict four independent nonnegative physical states.

    Output order:
        LAI, TAGP, TWLV, TWST, TWSO

    Outputs use normalized numerical scales.
    The parent fusion model restores physical units.
    """

    def __init__(self, input_size):

        super().__init__()

        self.linear = nn.Linear(
            input_size,
            4,
        )

    def forward(self, features):

        raw = self.linear(features)

        # Nonnegative leaf area index.
        lai = F.softplus(raw[:, 0])

        # Nonnegative vegetative biomass.
        twlv = F.softplus(raw[:, 1])
        twst = F.softplus(raw[:, 2])

        # Squared activation allows exact zero
        # storage-organ biomass.
        twso = raw[:, 3].square()

        # Derive total biomass rather than predicting
        # it independently.
        tagp = twlv + twst + twso

        return torch.stack(
            [
                lai,
                tagp,
                twlv,
                twst,
                twso,
            ],
            dim=-1,
        )


class ConstrainedPhysicsFusionLSTM(
    PhysicsFusionLSTM
):

    """
    Retains the original satellite encoder,
    physical encoder, masking, feature fusion,
    and NDVI prediction head.

    Replaces only the physical prediction head.
    """

    def __init__(
        self,
        satellite_input_size=5,
        satellite_hidden_size=16,
        physical_hidden_size=16,
        fusion_hidden_size=16,
    ):

        super().__init__(
            satellite_input_size=satellite_input_size,
            satellite_hidden_size=satellite_hidden_size,
            physical_hidden_size=physical_hidden_size,
            fusion_hidden_size=fusion_hidden_size,
        )

        expected_features = (
            "LAI",
            "TAGP",
            "TWLV",
            "TWST",
            "TWSO",
        )

        if tuple(PHYSICAL_FEATURES) != expected_features:

            raise ValueError(
                "Unexpected physical feature order."
            )

        # Conservation in normalized units requires
        # identical scales for all biomass variables.
        biomass_scales = self.physical_scale[1:]

        if not torch.all(
            biomass_scales == biomass_scales[0]
        ):

            raise ValueError(
                "Biomass scales must be identical."
            )

        self.physical_head = (
            ConstrainedPhysicalHead(
                fusion_hidden_size
            )
        )
