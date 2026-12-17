"""Trusted neural-operator wrappers for the Dataset B v2 contract."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recovery import model_inputs
from recovery.hard_constraints import apply_dynamic_dirichlet_torch


POINT_MODEL_NAMES = frozenset({"mionet_v2", "vanilla_deeponet_v2"})
FIELD_MODEL_NAMES = frozenset({"fno2d_v2", "fno2d_conditioned_v2"})
# Field models that additionally consume the shared forcing-history branch.
FORCING_CONDITIONED_MODEL_NAMES = frozenset({"fno2d_conditioned_v2"})


@dataclass(frozen=True)
class ModelDimensions:
    branch_widths: tuple[int, ...]
    local_feature_width: int = len(model_inputs.OPERATOR_LOCAL_FEATURE_NAMES)
    fno_channels: int = len(model_inputs.FNO_CHANNEL_NAMES)

    @property
    def branch_width(self) -> int:
        return sum(self.branch_widths)

    @property
    def point_trunk_width(self) -> int:
        return 3 + self.local_feature_width


def dimensions_from_data(data: Mapping[str, np.ndarray]) -> ModelDimensions:
    widths = []
    for key in model_inputs.BRANCH_ARRAYS:
        values = np.asarray(data[key])
        if values.ndim < 2:
            raise ValueError(f"{key} must have a scenario dimension and features")
        widths.append(int(np.prod(values.shape[1:])))
    return ModelDimensions(tuple(widths))


class MLP(nn.Module):
    def __init__(self, dimensions: Sequence[int], activation: type[nn.Module] = nn.GELU):
        super().__init__()
        layers: list[nn.Module] = []
        for index, (input_width, output_width) in enumerate(
            zip(dimensions[:-1], dimensions[1:])
        ):
            linear = nn.Linear(input_width, output_width)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if index < len(dimensions) - 2:
                layers.append(activation())
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


def _check_point_inputs(
    dimensions: ModelDimensions,
    branch_inputs: torch.Tensor,
    query_coordinates: torch.Tensor,
    local_features: torch.Tensor,
) -> None:
    if branch_inputs.ndim != 2 or branch_inputs.shape[1] != dimensions.branch_width:
        raise ValueError(
            f"branch_inputs must have shape (batch,{dimensions.branch_width})"
        )
    if query_coordinates.ndim != 2 or query_coordinates.shape[1] != 3:
        raise ValueError("query_coordinates must have shape (batch,3)")
    if (
        local_features.ndim != 2
        or local_features.shape[1] != dimensions.local_feature_width
    ):
        raise ValueError(
            "local_features must have shape "
            f"(batch,{dimensions.local_feature_width})"
        )
    if not (
        branch_inputs.shape[0]
        == query_coordinates.shape[0]
        == local_features.shape[0]
    ):
        raise ValueError("point-model inputs must have the same batch dimension")


def _apply_point_boundary(
    raw_output: torch.Tensor,
    query_coordinates: torch.Tensor,
    prescribed_left: torch.Tensor | None,
    prescribed_right: torch.Tensor | None,
    use_hard_boundary: bool,
) -> torch.Tensor:
    if not use_hard_boundary:
        return raw_output
    if prescribed_left is None or prescribed_right is None:
        raise ValueError("hard boundary mode requires prescribed left/right values")
    return apply_dynamic_dirichlet_torch(
        raw_output,
        query_coordinates[:, 0:1],
        prescribed_left.reshape(-1, 1),
        prescribed_right.reshape(-1, 1),
    )


class MIONetV2(nn.Module):
    """Six-branch MIONet for complete v2 forcing groups plus a local trunk."""

    def __init__(
        self,
        dimensions: ModelDimensions,
        *,
        latent: int = 128,
        branch_hidden: int = 128,
        trunk_hidden: int = 128,
        use_hard_boundary: bool = True,
    ) -> None:
        super().__init__()
        self.dimensions = dimensions
        self.use_hard_boundary = use_hard_boundary
        self.branches = nn.ModuleList(
            [
                MLP((width, branch_hidden, branch_hidden, latent))
                for width in dimensions.branch_widths
            ]
        )
        self.branch_fusion = MLP(
            (len(dimensions.branch_widths) * latent, 2 * latent, latent)
        )
        self.trunk = MLP(
            (
                dimensions.point_trunk_width,
                trunk_hidden,
                trunk_hidden,
                latent,
            )
        )
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.operator_scale = math.sqrt(float(latent))

    def forward(
        self,
        branch_inputs: torch.Tensor,
        query_coordinates: torch.Tensor,
        local_features: torch.Tensor,
        prescribed_left: torch.Tensor | None = None,
        prescribed_right: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _check_point_inputs(
            self.dimensions, branch_inputs, query_coordinates, local_features
        )
        pieces = torch.split(branch_inputs, self.dimensions.branch_widths, dim=1)
        branch = self.branch_fusion(
            torch.cat(
                [network(piece) for network, piece in zip(self.branches, pieces)],
                dim=1,
            )
        )
        trunk = self.trunk(torch.cat((query_coordinates, local_features), dim=1))
        raw = torch.sum(branch * trunk, dim=1, keepdim=True) / self.operator_scale
        raw = raw + self.bias
        return _apply_point_boundary(
            raw,
            query_coordinates,
            prescribed_left,
            prescribed_right,
            self.use_hard_boundary,
        )


class VanillaDeepONetV2(nn.Module):
    """Single-branch data-only DeepONet using the identical v2 information."""

    def __init__(
        self,
        dimensions: ModelDimensions,
        *,
        latent: int = 128,
        branch_hidden: int = 256,
        trunk_hidden: int = 128,
        use_hard_boundary: bool = False,
    ) -> None:
        super().__init__()
        self.dimensions = dimensions
        self.use_hard_boundary = use_hard_boundary
        self.branch = MLP(
            (
                dimensions.branch_width,
                branch_hidden,
                branch_hidden,
                latent,
            )
        )
        self.trunk = MLP(
            (
                dimensions.point_trunk_width,
                trunk_hidden,
                trunk_hidden,
                latent,
            )
        )
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        branch_inputs: torch.Tensor,
        query_coordinates: torch.Tensor,
        local_features: torch.Tensor,
        prescribed_left: torch.Tensor | None = None,
        prescribed_right: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _check_point_inputs(
            self.dimensions, branch_inputs, query_coordinates, local_features
        )
        branch = self.branch(branch_inputs)
        trunk = self.trunk(torch.cat((query_coordinates, local_features), dim=1))
        raw = torch.sum(branch * trunk, dim=1, keepdim=True) + self.bias
        return _apply_point_boundary(
            raw,
            query_coordinates,
            prescribed_left,
            prescribed_right,
            self.use_hard_boundary,
        )


class SpectralConv2d(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, modes: int) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.modes = modes
        scale = 1.0 / (input_channels * output_channels)
        self.positive_weights = nn.Parameter(
            scale
            * torch.rand(
                input_channels, output_channels, modes, modes, dtype=torch.cfloat
            )
        )
        self.negative_weights = nn.Parameter(
            scale
            * torch.rand(
                input_channels, output_channels, modes, modes, dtype=torch.cfloat
            )
        )

    @staticmethod
    def _multiply(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", values, weights)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, _, rows, columns = values.shape
        available_columns = columns // 2 + 1
        modes_rows = min(self.modes, rows // 2)
        modes_columns = min(self.modes, available_columns)
        transformed = torch.fft.rfft2(values)
        output = torch.zeros(
            batch,
            self.output_channels,
            rows,
            available_columns,
            dtype=torch.cfloat,
            device=values.device,
        )
        output[:, :, :modes_rows, :modes_columns] = self._multiply(
            transformed[:, :, :modes_rows, :modes_columns],
            self.positive_weights[:, :, :modes_rows, :modes_columns],
        )
        output[:, :, -modes_rows:, :modes_columns] = self._multiply(
            transformed[:, :, -modes_rows:, :modes_columns],
            self.negative_weights[:, :, :modes_rows, :modes_columns],
        )
        return torch.fft.irfft2(output, s=(rows, columns))


class FNO2dV2(nn.Module):
    """Grid-native FNO consuming the 15 declared Dataset B v2 channels."""

    def __init__(
        self,
        dimensions: ModelDimensions,
        *,
        width: int = 18,
        modes: int = 12,
        layers: int = 4,
        use_hard_boundary: bool = False,
    ) -> None:
        super().__init__()
        self.dimensions = dimensions
        self.use_hard_boundary = use_hard_boundary
        self.lift = nn.Linear(dimensions.fno_channels, width)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(width, width, modes) for _ in range(layers)]
        )
        self.local_layers = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(layers)]
        )
        self.project_hidden = nn.Linear(width, 128)
        self.project_output = nn.Linear(128, 1)

    def forward(
        self,
        inputs: torch.Tensor,
        prescribed_left: torch.Tensor | None = None,
        prescribed_right: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.dimensions.fno_channels:
            raise ValueError(
                "inputs must have shape "
                f"(batch,{self.dimensions.fno_channels},row,column)"
            )
        values = self.lift(inputs.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        for index, (spectral, local) in enumerate(
            zip(self.spectral_layers, self.local_layers)
        ):
            values = spectral(values) + local(values)
            if index < len(self.spectral_layers) - 1:
                values = F.gelu(values)
        values = values.permute(0, 2, 3, 1)
        raw = self.project_output(F.gelu(self.project_hidden(values))).permute(
            0, 3, 1, 2
        )
        if not self.use_hard_boundary:
            return raw
        if prescribed_left is None or prescribed_right is None:
            raise ValueError("hard boundary mode requires prescribed left/right values")
        x_channel = model_inputs.FNO_CHANNEL_NAMES.index("x")
        return apply_dynamic_dirichlet_torch(
            raw,
            inputs[:, x_channel : x_channel + 1],
            prescribed_left.reshape(-1, 1, 1, 1),
            prescribed_right.reshape(-1, 1, 1, 1),
        )


class FNO2dConditionedV2(nn.Module):
    """Grid-native FNO conditioned on the complete prescribed forcing history.

    :class:`FNO2dV2` sees each forcing only at the queried time. Transient
    unconfined flow is parabolic, so the head at a given time is a functional
    of the whole forcing history and the instantaneous field channels cannot
    determine it. This variant additionally consumes the identical branch
    vector used by the point operators, so every compared architecture
    receives the same declared information.
    """

    def __init__(
        self,
        dimensions: ModelDimensions,
        *,
        width: int = 18,
        modes: int = 11,
        layers: int = 4,
        branch_hidden: int = 66,
        use_hard_boundary: bool = True,
    ) -> None:
        super().__init__()
        self.dimensions = dimensions
        self.use_hard_boundary = use_hard_boundary
        self.lift = nn.Linear(dimensions.fno_channels, width)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(width, width, modes) for _ in range(layers)]
        )
        self.local_layers = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(layers)]
        )
        self.branch = MLP(
            (dimensions.branch_width, branch_hidden, branch_hidden)
        )
        # Feature-wise modulation. Zero initialization makes the conditioning
        # pathway initially inert, so forcing-history dependence is learned
        # rather than imposed at initialization. This does not make the model
        # equivalent to FNO2dV2: the two use different spectral-mode counts,
        # are initialized independently, and differ in boundary treatment.
        self.modulation_layers = nn.ModuleList(
            [nn.Linear(branch_hidden, 2 * width) for _ in range(layers)]
        )
        for modulation in self.modulation_layers:
            nn.init.zeros_(modulation.weight)
            nn.init.zeros_(modulation.bias)
        self.project_hidden = nn.Linear(width, 128)
        self.project_output = nn.Linear(128, 1)

    def forward(
        self,
        inputs: torch.Tensor,
        branch_inputs: torch.Tensor,
        prescribed_left: torch.Tensor | None = None,
        prescribed_right: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.dimensions.fno_channels:
            raise ValueError(
                "inputs must have shape "
                f"(batch,{self.dimensions.fno_channels},row,column)"
            )
        if (
            branch_inputs.ndim != 2
            or branch_inputs.shape[1] != self.dimensions.branch_width
        ):
            raise ValueError(
                "branch_inputs must have shape "
                f"(batch,{self.dimensions.branch_width})"
            )
        if branch_inputs.shape[0] != inputs.shape[0]:
            raise ValueError("field and branch inputs must share a batch size")
        code = F.gelu(self.branch(branch_inputs))
        values = self.lift(inputs.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        for index, (spectral, local, modulation) in enumerate(
            zip(self.spectral_layers, self.local_layers, self.modulation_layers)
        ):
            values = spectral(values) + local(values)
            scale, shift = torch.chunk(modulation(code), 2, dim=1)
            values = (
                values * (1.0 + scale[:, :, None, None])
                + shift[:, :, None, None]
            )
            if index < len(self.spectral_layers) - 1:
                values = F.gelu(values)
        values = values.permute(0, 2, 3, 1)
        raw = self.project_output(F.gelu(self.project_hidden(values))).permute(
            0, 3, 1, 2
        )
        if not self.use_hard_boundary:
            return raw
        if prescribed_left is None or prescribed_right is None:
            raise ValueError("hard boundary mode requires prescribed left/right values")
        x_channel = model_inputs.FNO_CHANNEL_NAMES.index("x")
        return apply_dynamic_dirichlet_torch(
            raw,
            inputs[:, x_channel : x_channel + 1],
            prescribed_left.reshape(-1, 1, 1, 1),
            prescribed_right.reshape(-1, 1, 1, 1),
        )


def field_model_forward(
    model: nn.Module,
    model_name: str,
    batch,
    device: torch.device,
) -> torch.Tensor:
    """Run one grid-native field model on a prepared FNO batch.

    Forcing-history conditioned variants additionally consume the shared
    operator branch vector carried on the batch, so every call site invokes
    both field architectures through one code path.
    """
    inputs = torch.from_numpy(batch.inputs).to(device)
    left = torch.from_numpy(batch.prescribed_left).to(device)
    right = torch.from_numpy(batch.prescribed_right).to(device)
    if model_name in FORCING_CONDITIONED_MODEL_NAMES:
        return model(
            inputs,
            torch.from_numpy(batch.branch_inputs).to(device),
            left,
            right,
        )
    return model(inputs, left, right)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


CAPACITY_REFERENCE = 376_000


def build_capacity_matched_models(
    dimensions: ModelDimensions,
) -> dict[str, nn.Module]:
    """Return the frozen production-capacity architecture configurations."""
    return {
        "mionet_v2": MIONetV2(
            dimensions,
            latent=128,
            branch_hidden=61,
            trunk_hidden=128,
            use_hard_boundary=True,
        ),
        "vanilla_deeponet_v2": VanillaDeepONetV2(
            dimensions,
            latent=128,
            branch_hidden=307,
            trunk_hidden=128,
            use_hard_boundary=False,
        ),
        "fno2d_v2": FNO2dV2(
            dimensions,
            width=18,
            modes=12,
            layers=4,
            use_hard_boundary=False,
        ),
        # Information-matched, hard-boundary FNO. Spectral modes are reduced
        # from 12 to 11 so the added branch encoder keeps the shared capacity.
        "fno2d_conditioned_v2": FNO2dConditionedV2(
            dimensions,
            width=18,
            modes=11,
            layers=4,
            branch_hidden=66,
            use_hard_boundary=True,
        ),
    }
