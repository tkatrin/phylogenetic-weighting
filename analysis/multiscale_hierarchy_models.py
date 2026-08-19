from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MultiscaleHierarchyConfig:
    input_dim: int
    hidden_dim: int = 128
    local_dim: int = 64
    context_dim: int = 64
    dropout: float = 0.05
    minimum_scale: float = 0.005
    maximum_correction: float = 0.50


class MultiscaleHierarchyWeighting(nn.Module):
    """Soft bottom-up analogue of the recursive GSC94 tree traversal.

    The five distance quantiles already supplied by ``FamilyKernelStore`` act
    as fine-to-coarse levels. At every level, a symmetric RBF neighbourhood
    defines a soft clade. Positive branch mass is shared inside that clade in
    proportion to the mass accumulated at finer levels, mirroring the GSC94
    recursion. The construction is permutation equivariant and uses the exact
    same sequence features and pairwise distances as the adaptive-kernel model.
    """

    def __init__(self, config: MultiscaleHierarchyConfig) -> None:
        super().__init__()
        self.config = config
        self.local_encoder = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.local_dim),
            nn.LayerNorm(config.local_dim),
            nn.GELU(),
        )
        context_input_dim = 3 * config.local_dim + 8
        self.context_encoder = nn.Sequential(
            nn.Linear(context_input_dim, config.context_dim),
            nn.LayerNorm(config.context_dim),
            nn.GELU(),
            nn.Linear(config.context_dim, config.context_dim),
            nn.GELU(),
        )
        self.initial_state = nn.Sequential(
            nn.Linear(config.local_dim + config.context_dim, config.local_dim),
            nn.Tanh(),
        )
        self.terminal_head = nn.Sequential(
            nn.Linear(config.local_dim + config.context_dim, config.local_dim),
            nn.GELU(),
            nn.Linear(config.local_dim, 1),
        )
        self.terminal_alpha_head = nn.Linear(config.context_dim, 1)
        recurrent_input = config.local_dim + config.context_dim + 4
        self.hierarchy_cell = nn.GRUCell(recurrent_input, config.local_dim)
        self.branch_head = nn.Sequential(
            nn.Linear(config.local_dim + config.context_dim, config.local_dim),
            nn.GELU(),
            nn.Linear(config.local_dim, 1),
        )
        self.component_gate = nn.Linear(config.context_dim, 6)
        self.correction_head = nn.Sequential(
            nn.Linear(config.local_dim + config.context_dim, config.local_dim),
            nn.GELU(),
            nn.Linear(config.local_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        distances: torch.Tensor,
        family_statistics: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("features must be [sequences, features]")
        if distances.shape != (len(features), len(features)):
            raise ValueError("distances must be a square family matrix")
        if family_statistics.shape != (8,):
            raise ValueError("family_statistics must contain eight values")

        local = self.local_encoder(features)
        local_mean = local.mean(dim=0)
        local_std = torch.sqrt(
            (local - local_mean).square().mean(dim=0) + 1e-6
        )
        local_max = local.amax(dim=0)
        context = self.context_encoder(
            torch.cat(
                [local_mean, local_std, local_max, family_statistics], dim=0
            )
        )
        repeated_context = context.unsqueeze(0).expand(len(features), -1)
        local_context = torch.cat([local, repeated_context], dim=1)
        state = self.initial_state(local_context)

        if len(features) == 1:
            nearest_distance = torch.ones(1, device=features.device)
        else:
            diagonal_mask = torch.eye(
                len(features), dtype=torch.bool, device=features.device
            )
            nearest_distance = distances.masked_fill(diagonal_mask, float("inf")).amin(
                dim=1
            )
        terminal_alpha = 0.05 + 1.50 * torch.sigmoid(
            self.terminal_alpha_head(context).squeeze()
        )
        terminal_residual = 0.50 * torch.tanh(
            self.terminal_head(local_context).squeeze(-1)
        )
        terminal_residual = terminal_residual - terminal_residual.mean()
        terminal_mass = (
            nearest_distance.clamp_min(1e-4).pow(terminal_alpha)
            * torch.exp(terminal_residual)
            + 1e-4
        )
        terminal_distribution = F.softmax(terminal_mass.log(), dim=0)
        accumulated_mass = terminal_distribution
        component_distributions = [terminal_distribution]
        previous_density = torch.ones_like(terminal_mass)
        observed_scales = []
        # These nested cardinalities correspond to terminal/small/medium/large
        # clades rather than arbitrary distance thresholds. They are internal
        # receptive fields, not additional precomputed input features.
        neighborhood_sizes = (2, 4, 16, 64, len(features))
        family_log_size = math.log1p(len(features))
        for requested_size in neighborhood_sizes:
            neighborhood_size = min(requested_size, len(features))
            if neighborhood_size == len(features):
                row_scale = distances.amax(dim=1).clamp_min(
                    self.config.minimum_scale
                )
            else:
                row_scale = torch.kthvalue(
                    distances, k=neighborhood_size, dim=1
                ).values.clamp_min(self.config.minimum_scale)
            directed_kernel = torch.exp(
                -(
                    distances
                    / row_scale.unsqueeze(1).clamp_min(1e-6)
                ).square()
            )
            kernel = 0.5 * (directed_kernel + directed_kernel.T)
            kernel.fill_diagonal_(1.0)
            observed_scales.append(row_scale.mean())
            density = kernel.sum(dim=1).clamp_min(1.0)
            clade_mass = (kernel @ accumulated_mass).clamp_min(1e-6)
            log_density = torch.log(density) / max(family_log_size, 1e-6)
            density_growth = torch.log(
                density / previous_density.clamp_min(1e-6)
            )
            log_allocation = torch.log(
                accumulated_mass / clade_mass
            ).clamp(min=-12.0, max=0.0)
            relative_scale = torch.full_like(
                log_density,
                math.log1p(neighborhood_size) / max(family_log_size, 1e-6),
            )
            recurrent_features = torch.cat(
                [
                    local,
                    repeated_context,
                    log_density.unsqueeze(1),
                    density_growth.unsqueeze(1),
                    log_allocation.unsqueeze(1),
                    relative_scale.unsqueeze(1),
                ],
                dim=1,
            )
            state = self.hierarchy_cell(recurrent_features, state)

            branch_potential = F.softplus(
                self.branch_head(
                    torch.cat([state, repeated_context], dim=1)
                ).squeeze(-1)
            )
            # Nearby leaves receive the same soft branch length. Its mass is
            # then apportioned proportionally to the already accumulated mass,
            # which is the defining recursive operation of GSC94.
            shared_branch = (kernel @ branch_potential) / density
            contribution = (
                shared_branch * accumulated_mass / clade_mass
            )
            contribution_distribution = contribution / contribution.sum().clamp_min(
                1e-8
            )
            component_distributions.append(contribution_distribution)
            accumulated_mass = accumulated_mass + contribution_distribution
            previous_density = density

        correction = self.config.maximum_correction * torch.tanh(
            self.correction_head(
                torch.cat([state, repeated_context], dim=1)
            ).squeeze(-1)
        )
        correction = correction - correction.mean()
        component_mixture = F.softmax(self.component_gate(context), dim=0)
        hierarchical_probability = (
            torch.stack(component_distributions, dim=1) * component_mixture
        ).sum(dim=1)
        logits = torch.log(hierarchical_probability.clamp_min(1e-8)) + correction
        log_probability = F.log_softmax(logits, dim=0)
        probability = log_probability.exp()
        weight = len(features) * probability
        neff = 1.0 / probability.square().sum().clamp_min(1e-12)

        return {
            "weight": weight,
            "probability": probability,
            "log_probability": log_probability,
            "neff": neff,
            "correction": correction,
            "terminal_mass_fraction": component_mixture[0],
            "scale_0_fraction": component_mixture[1],
            "scale_1_fraction": component_mixture[2],
            "scale_2_fraction": component_mixture[3],
            "scale_3_fraction": component_mixture[4],
            "scale_4_fraction": component_mixture[5],
            "minimum_scale": observed_scales[0],
            "maximum_scale": observed_scales[-1],
            "correction_rms": torch.sqrt(correction.square().mean() + 1e-12),
            "terminal_alpha": terminal_alpha,
        }
