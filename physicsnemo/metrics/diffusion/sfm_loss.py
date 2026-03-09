# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from physicsnemo.models.diffusion import SongUNetPosEmbd

"""
Physics-Informed Stochastic Flow Matching Loss with Thermodynamic Constraints

This module extends the PI-SFM loss with:
1. Precipitation conservation loss
2. Specific humidity conservation loss  
3. Supersaturation constraint: q <= q_sat(T, P)

Uses predicted surface pressure field for accurate saturation calculations.

References:
- Clausius-Clapeyron: August-Roche-Magnus approximation (Bolton, 1980)
"""

from typing import List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from physicsnemo.models.diffusion import SongUNetPosEmbd


class PISFMLossCC:
    """
    Physics-Informed Stochastic Flow Matching Loss with ConFIG gradient surgery.
    
    Includes:
    - Flow matching loss (SFM)
    - Encoder reconstruction loss
    - Precipitation conservation loss
    - Specific humidity conservation loss
    - Supersaturation constraint (thermodynamic)
    """
    
    def __init__(
        self,
        encoder_loss_type: str = "l2",
        # Precipitation statistics
        pr_mean_input: float = None,
        pr_std_input: float = None,
        pr_mean_output: float = None,
        pr_std_output: float = None,
        # Specific humidity statistics
        hus_mean_input: float = None,
        hus_std_input: float = None,
        hus_mean_output: float = None,
        hus_std_output: float = None,
        # Temperature statistics (for supersaturation)
        tas_mean_output: float = None,
        tas_std_output: float = None,
        # Surface pressure statistics (for supersaturation)
        ps_mean_output: float = None,
        ps_std_output: float = None,
        ps_units: str = "Pa",  # "Pa" or "hPa"
        # Model configuration
        upsample_factor: int = None,
        divergence_penalty: bool = False,
        sigma_min: Union[List[float], float] = 0.002,
        sigma_data: float = 0.5,
        # Precipitation mode
        use_log_precipitation: bool = True,
        conservation_loss_mode: str = "log",
        # Supersaturation constraint parameters
        supersaturation_margin: float = 0.01,
        enable_supersaturation_loss: bool = True,
    ):
        """
        Initialize the PI-SFM loss function.
        
        Args:
            encoder_loss_type: Type of encoder loss ('l1', 'l2', or None)
            pr_mean_input/std_input: Input precipitation normalization stats
            pr_mean_output/std_output: Output precipitation normalization stats
            hus_mean_input/std_input: Input humidity normalization stats
            hus_mean_output/std_output: Output humidity normalization stats
            tas_mean_output/std_output: Output temperature normalization stats [K]
            ps_mean_output/std_output: Output surface pressure normalization stats
            ps_units: Units of pressure field ("Pa" or "hPa")
            upsample_factor: Spatial upsampling factor (LR to HR)
            sigma_min: Minimum noise level
            sigma_data: Data standard deviation for weighting
            use_log_precipitation: Whether precipitation is in log space
            conservation_loss_mode: Mode for conservation loss ('log', 'l2', etc.)
            supersaturation_margin: Allowed margin above saturation (0 = strict)
            enable_supersaturation_loss: Whether to compute supersaturation loss
        """
        self.use_log_precipitation = use_log_precipitation
        self.encoder_loss_type = encoder_loss_type
        self.sigma_min = sigma_min
        self.sigma_data = sigma_data
        self.divergence_penalty = divergence_penalty

        if encoder_loss_type not in ["l1", "l2", None]:
            raise ValueError(
                f"encoder_loss_type should be one of ['l1', 'l2', None] not {encoder_loss_type}"
            )
        
        self.conservation_loss_mode = conservation_loss_mode

        if conservation_loss_mode not in ["log", "symmetric", "relative", "l2"]:
            raise ValueError(
                f"conservation_loss_mode should be one of "
                f"['log', 'symmetric', 'relative', 'l2'] not {conservation_loss_mode}"
            )
        
        # Validate required statistics for conservation losses
        if any(x is None for x in [pr_mean_input, pr_std_input, 
                                   pr_mean_output, pr_std_output, 
                                   hus_mean_input, hus_mean_output, 
                                   hus_std_input, hus_std_output]):
            raise ValueError(
                "All precipitation and humidity statistics must be provided"
            )
        
        if upsample_factor is None:
            raise ValueError("upsample_factor must be provided")
        
        # Store normalization statistics
        self.pr_mean_input = pr_mean_input
        self.pr_std_input = pr_std_input
        self.pr_mean_output = pr_mean_output
        self.pr_std_output = pr_std_output
        self.hus_mean_input = hus_mean_input
        self.hus_mean_output = hus_mean_output
        self.hus_std_input = hus_std_input
        self.hus_std_output = hus_std_output
        self.tas_mean_output = tas_mean_output
        self.tas_std_output = tas_std_output
        self.ps_mean_output = ps_mean_output
        self.ps_std_output = ps_std_output
        self.ps_units = ps_units
        self.upsample_factor = upsample_factor
        
        # Supersaturation constraint parameters
        self.supersaturation_margin = supersaturation_margin
        self.enable_supersaturation_loss = enable_supersaturation_loss
        
        # Validate supersaturation requirements
        if enable_supersaturation_loss:
            if tas_mean_output is None or tas_std_output is None:
                raise ValueError(
                    "Temperature statistics (tas_mean_output, tas_std_output) "
                    "required for supersaturation constraint"
                )
            if ps_mean_output is None or ps_std_output is None:
                raise ValueError(
                    "Pressure statistics (ps_mean_output, ps_std_output) "
                    "required for supersaturation constraint"
                )
        
        # Channel indices (set dynamically from metadata)
        self.pr_channel_idx = None
        self.hus_channel_idx = None
        self.tas_channel_idx = None
        self.ps_channel_idx = None

    # =========================================================================
    #                     SUPERSATURATION CONSTRAINT
    # =========================================================================
    
    def _compute_saturation_vapor_pressure(
        self,
        temperature_K: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute saturation vapor pressure over liquid water.
        
        Uses the improved Magnus formula (Alduchov and Eskridge, 1996),
        accurate to within 0.1% for T in [-40°C, +50°C].
        
        Saturation is computed with respect to liquid water at all 
        temperatures, consistent with WMO convention for surface 
        humidity observations and reanalysis products.
        
        Args:
            temperature_K: Temperature in Kelvin [B, 1, H, W]
            
        Returns:
            Saturation vapor pressure in hPa [B, 1, H, W]
            
        Reference:
            Alduchov, O.A. and Eskridge, R.E. (1996). Improved Magnus Form 
            Approximation of Saturation Vapor Pressure. J. Appl. Meteor., 
            35(4), 601-609.
        """
        # Convert to Celsius
        T_C = temperature_K - 273.15
        
        # Clamp to valid range for Magnus formula
        T_C = torch.clamp(T_C, min=-40.0, max=50.0)
        
        # Improved Magnus formula (Alduchov & Eskridge, 1996)
        # Saturation over liquid water
        e_sat = 6.1094 * torch.exp(17.625 * T_C / (T_C + 243.04))
        
        return e_sat
    
    def _compute_saturation_specific_humidity(
        self,
        temperature_K: torch.Tensor,
        pressure_hPa: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute saturation specific humidity from temperature and pressure.
        
        q_sat = ε * e_s / (P - (1 - ε) * e_s)
        
        where ε = R_d / R_v ≈ 0.622
        
        Args:
            temperature_K: Temperature in Kelvin [B, 1, H, W]
            pressure_hPa: Pressure in hPa [B, 1, H, W]
            
        Returns:
            Saturation specific humidity in kg/kg [B, 1, H, W]
        """
        epsilon = 0.622  # R_d / R_v ratio of molar masses of vapor and dry air
        
        # Saturation vapor pressure [hPa]
        e_sat = self._compute_saturation_vapor_pressure(temperature_K)
        
        # Ensure P > e_sat for numerical stability
        pressure_safe = torch.clamp(pressure_hPa, min=e_sat + 1.0)
        
        # q_sat = ε * e_s / (P - (1-ε) * e_s)
        denominator = pressure_safe - (1 - epsilon) * e_sat
        denominator = torch.clamp(denominator, min=1.0)
        
        q_sat = epsilon * e_sat / denominator
        
        # Clamp to physical range [0, ~0.04 kg/kg]
        q_sat = torch.clamp(q_sat, min=0.0, max=0.1)
        
        return q_sat
    
    def _denormalize_pressure_to_hPa(
        self,
        pressure_norm: torch.Tensor,
    ) -> torch.Tensor:
        """
        Denormalize pressure field and convert to hPa.
        
        Args:
            pressure_norm: Normalized pressure field [B, 1, H, W]
            
        Returns:
            Pressure in hPa [B, 1, H, W]
        """
        pressure_phys = (pressure_norm * self.ps_std_output) + self.ps_mean_output
        
        if self.ps_units == "Pa":
            pressure_hPa = pressure_phys / 100.0
        elif self.ps_units == "hPa":
            pressure_hPa = pressure_phys
        else:
            raise ValueError(f"Unknown pressure units: {self.ps_units}")
        
        # Clamp to reasonable range [300, 1100] hPa
        pressure_hPa = torch.clamp(pressure_hPa, min=300.0, max=1100.0)
        
        return pressure_hPa
    
    def _compute_supersaturation_loss(
        self,
        D_x_t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute supersaturation penalty loss.
        
        Penalizes predictions where q > q_sat(T, P):
            L = mean(max(0, (q - q_sat) / q_sat)^2)
        
        Args:
            D_x_t: Denoiser prediction [B, C, H, W]
            
        Returns:
            Supersaturation loss per sample [B]
        """
        # Extract channels
        hus_pred_norm = D_x_t.narrow(1, self.hus_channel_idx, 1)
        tas_pred_norm = D_x_t.narrow(1, self.tas_channel_idx, 1)
        ps_pred_norm = D_x_t.narrow(1, self.ps_channel_idx, 1)
        
        # Denormalize to physical units
        # hus_phys = (hus_pred_norm * self.hus_std_output) + self.hus_mean_output  # kg/kg
        tas_phys = (tas_pred_norm * self.tas_std_output) + self.tas_mean_output  # K
        ps_hPa = self._denormalize_pressure_to_hPa(ps_pred_norm)  # hPa
        
        # Compute saturation specific humidity
        q_sat_phys = self._compute_saturation_specific_humidity(tas_phys, ps_hPa)  # kg/kg
        # Apply relative margin for formula uncertainty (~1%)
        q_sat_phys = q_sat_phys * (1.0 + self.supersaturation_margin)
        # Transform q_sat to normalized space (same as hus_pred_norm)
        q_sat_norm = (q_sat_phys - self.hus_mean_output) / self.hus_std_output

        # Supersaturation violation - normalized
        violation = torch.clamp(hus_pred_norm - q_sat_norm, min=0.0)
        
        # Normalize by q_sat for scale-invariance
        # normalized_violation = violation #/ (q_sat + 1e-10)
        
        # MSE loss per sample
        loss = (violation ** 2).mean(dim=(1, 2, 3))
        
        return loss

    # =========================================================================
    #                     CONSERVATION LOSS HELPERS
    # =========================================================================
    
    def _get_cos_weights(self, lat_hr: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Compute cos(lat) weights for area-weighted coarsening."""
        lat_rad = torch.deg2rad(lat_hr.to(device))
        cos_weights_1d = torch.cos(lat_rad)
        cos_weights_2d = cos_weights_1d.unsqueeze(1)
        return cos_weights_2d

    def _cosine_weighted_coarsen(
        self,
        field_hr: torch.Tensor,
        lat_hr: torch.Tensor,
    ) -> torch.Tensor:
        """Coarsen high-resolution field using cos(lat) area weighting."""
        B, C, H_hr, W_hr = field_hr.shape
        factor = self.upsample_factor
        H_lr = H_hr // factor
        W_lr = W_hr // factor
        
        cos_weights = self._get_cos_weights(lat_hr, field_hr.device)
        field_blocks = field_hr.view(B, C, H_lr, factor, W_lr, factor)
        weights_blocks = cos_weights.view(1, 1, H_lr, factor, 1, 1)
        
        weighted_sum = (field_blocks * weights_blocks).sum(dim=(3, 5))
        weight_sum = weights_blocks.sum(dim=(3, 5)) * factor
        
        coarsened = weighted_sum / weight_sum
        return coarsened

    def _denormalize_and_reverse_log(
        self, 
        normalized_logpr: torch.Tensor,
        mean: float,
        std: float,
        detach: bool = False
    ) -> torch.Tensor:
        """Denormalize and reverse log transform for precipitation."""
        if detach:
            logpr = normalized_logpr.detach().mul(std).add_(mean)
        else:
            logpr = normalized_logpr * std + mean
        
        pr = torch.exp(logpr) - 1e-5
        del logpr
        return pr
    
    def _compute_conservation_loss(
        self,
        pred_coarse: torch.Tensor,
        target_coarse: torch.Tensor,
        mode: str = None,
        mean: float = None,
        std: float = None,
    ) -> torch.Tensor:
        """Compute conservation loss with scale-invariant options."""
        if mode is None:
            mode = self.conservation_loss_mode
        
        eps = 1e-5
        
        if mode == "log":
            log_pred = torch.log(pred_coarse.clamp(min=eps))
            log_target = torch.log(target_coarse.detach().clamp(min=eps))
            loss = F.mse_loss(log_pred, log_target, reduction="none").mean(dim=(1, 2, 3))
            
        elif mode == "l2":
            if mean is not None and std is not None:
                pred_norm = (pred_coarse - mean) / std
                target_norm = (target_coarse.detach() - mean) / std
                loss = F.mse_loss(pred_norm, target_norm, reduction="none").mean(dim=(1, 2, 3))
            else:
                loss = F.mse_loss(
                    pred_coarse, target_coarse.detach(), reduction="none"
                ).mean(dim=(1, 2, 3))
        
        else:
            raise ValueError(f"Unknown conservation loss mode: {mode}")
        
        return loss
    
    def _compute_physical_loss_pr(
        self, 
        x_low: torch.Tensor, 
        D_x_t: torch.Tensor,
        lat_hr: torch.Tensor = None,
    ) -> torch.Tensor:
        """Calculate conservation loss for precipitation."""
        pr_D_x_t_norm = D_x_t.narrow(1, self.pr_channel_idx, 1)
        
        if self.use_log_precipitation:
            pr_x_low = self._denormalize_and_reverse_log(
                x_low, self.pr_mean_input, self.pr_std_input, detach=True
            )
            pr_D_x_t = self._denormalize_and_reverse_log(
                pr_D_x_t_norm, self.pr_mean_output, self.pr_std_output, detach=False
            )
        else:
            pr_x_low = (x_low.detach() * self.pr_std_input) + self.pr_mean_input
            pr_D_x_t = (pr_D_x_t_norm * self.pr_std_output) + self.pr_mean_output
        
        del x_low, pr_D_x_t_norm
        
        if lat_hr is not None:
            pr_D_x_t_coarse = self._cosine_weighted_coarsen(pr_D_x_t, lat_hr)
        else:
            pr_D_x_t_coarse = F.avg_pool2d(
                pr_D_x_t, kernel_size=self.upsample_factor, stride=self.upsample_factor
            )
        del pr_D_x_t

        if self.use_log_precipitation:
            pr_D_x_t_coarse = torch.log(pr_D_x_t_coarse + 1e-5)
            pr_x_low = torch.log(pr_x_low + 1e-5)

        physical_loss = self._compute_conservation_loss(
            pr_D_x_t_coarse, pr_x_low,
            mode=self.conservation_loss_mode,
            mean=self.pr_mean_input, std=self.pr_std_input,
        )
        
        del pr_D_x_t_coarse, pr_x_low
        return physical_loss

    def _compute_physical_loss_hus(
        self, 
        x_low: torch.Tensor, 
        D_x_t: torch.Tensor,
        lat_hr: torch.Tensor = None,
    ) -> torch.Tensor:
        """Calculate conservation loss for specific humidity."""
        hus_D_x_t = D_x_t.narrow(1, self.hus_channel_idx, 1)
        
        hus_x_low = (x_low.detach() * self.hus_std_input) + self.hus_mean_input
        del x_low
        
        hus_D_x_t_phys = (hus_D_x_t * self.hus_std_output) + self.hus_mean_output
        
        if lat_hr is not None:
            hus_D_x_t_coarse = self._cosine_weighted_coarsen(hus_D_x_t_phys, lat_hr)
        else:
            hus_D_x_t_coarse = F.avg_pool2d(
                hus_D_x_t_phys, kernel_size=self.upsample_factor, stride=self.upsample_factor
            )
        del hus_D_x_t_phys
        
        physical_loss = self._compute_conservation_loss(
            hus_D_x_t_coarse, hus_x_low,
            mode=self.conservation_loss_mode,
            mean=self.hus_mean_input, std=self.hus_std_input,
        )
        
        del hus_D_x_t_coarse, hus_x_low
        return physical_loss

    # =========================================================================
    #                           MAIN CALL METHOD
    # =========================================================================
    
    def __call__(
        self,
        denoiser_net: torch.nn.Module,
        encoder_net: torch.nn.Module,
        img_clean: torch.Tensor,
        img_lr: torch.Tensor,
        metadata: dict = None,
    ):
        """
        Compute all loss components for PI-SFM training.
        
        Returns:
            sfm_loss: Flow matching loss [B]
            encoder_loss: Encoder reconstruction loss [B]
            physical_loss_pr: Precipitation conservation loss [B]
            physical_loss_hus: Humidity conservation loss [B]
            supersaturation_loss: Supersaturation constraint loss [B]
        """
        # Get sigma_max
        if isinstance(denoiser_net, torch.nn.parallel.DistributedDataParallel):
            sigma_max_per_channel = denoiser_net.module.get_sigma_max().to(
                device=img_clean.device
            )
        else:
            sigma_max_per_channel = denoiser_net.get_sigma_max().to(
                device=img_clean.device
            )

        # Clamp to min value
        if not isinstance(self.sigma_min, float) and len(self.sigma_min) > 1:
            sigma_max_per_channel = torch.maximum(
                sigma_max_per_channel,
                torch.tensor(self.sigma_min, device=img_clean.device),
            )
            sigma_max = 1.0
        else:
            sigma_max = torch.maximum(
                sigma_max_per_channel,
                torch.tensor(self.sigma_min, device=img_clean.device),
            )[0]

        # Sample noise level
        rnd_uniform = torch.rand([img_clean.shape[0], 1, 1, 1], device=img_clean.device)
        sampled_sigma = rnd_uniform * sigma_max
        del rnd_uniform
        
        weight = (sampled_sigma**2 + self.sigma_data**2) / (
            sampled_sigma * self.sigma_data
        ) ** 2

        x_tot = torch.cat((img_clean, img_lr), dim=1)
        x_1 = x_tot.narrow(1, 0, img_clean.shape[1])
        x_low = x_tot.narrow(1, img_clean.shape[1], img_lr.shape[1])

        # Encode low resolution data
        if isinstance(encoder_net, SongUNetPosEmbd) or (
            isinstance(encoder_net, nn.parallel.DistributedDataParallel)
            and isinstance(encoder_net.module, SongUNetPosEmbd)
        ):
            x_0 = encoder_net(x_low, noise_labels=torch.tensor([0]), class_labels=None)
        else:
            x_0 = encoder_net(x_low)

        # Convert sigma to time
        time = 1 - sampled_sigma / sigma_max

        # Create noisy interpolation
        x_t = ((1 - time) * x_0) + (time * x_1)
        
        if not isinstance(self.sigma_min, float) and len(self.sigma_min) > 1:
            sigma_t = (
                sigma_max_per_channel.unsqueeze(0).unsqueeze(2).unsqueeze(2)
                * sampled_sigma
            )
        else:
            sigma_t = sampled_sigma
            
        noise = torch.randn_like(x_0)
        x_t_noisy = x_t.add(noise * sigma_t)
        del noise, x_t

        # Denoiser prediction
        D_x_t = denoiser_net(
            x=x_t_noisy,
            sigma=sampled_sigma,
            condition=x_low,
        )
        del x_t_noisy

        # SFM loss
        sfm_loss = (weight * ((D_x_t - x_1) ** 2)).mean(dim=(1, 2, 3))
        del weight

        # Encoder loss
        if self.encoder_loss_type == "l1":
            encoder_loss = F.l1_loss(x_1, x_0, reduction="none").mean(dim=(1, 2, 3))
        elif self.encoder_loss_type == "l2":
            encoder_loss = F.mse_loss(x_1, x_0, reduction="none").mean(dim=(1, 2, 3))
        elif self.encoder_loss_type is None:
            encoder_loss = torch.zeros_like(sfm_loss)
        
        # Physics weight: less penalty at high noise
        physics_weight = (1 - sampled_sigma.squeeze() / sigma_max)
        
        # Get latitude from metadata
        lat_hr = None
        if isinstance(metadata, dict) and 'lat_hr' in metadata:
            lat_hr_data = metadata['lat_hr']
            if isinstance(lat_hr_data, torch.Tensor):
                lat_hr = lat_hr_data.to(device=D_x_t.device, dtype=D_x_t.dtype)
            else:
                lat_hr = torch.tensor(lat_hr_data, device=D_x_t.device, dtype=D_x_t.dtype)
            if lat_hr.dim() > 1:
                lat_hr = lat_hr[0]

        # ==================== CONSERVATION LOSSES ====================
        
        # Precipitation conservation
        if isinstance(metadata, dict) and 'lowres_conservation_logpr' in metadata:
            self.pr_channel_idx = metadata['conservation_logpr_index'][0][0].item()
            x_low_original = metadata['lowres_conservation_logpr'].to(D_x_t.device)
            physical_loss_pr = self._compute_physical_loss_pr(
                x_low_original, D_x_t, lat_hr
            ) * physics_weight
            del x_low_original
        elif isinstance(metadata, dict) and 'lowres_conservation_pr' in metadata:
            self.pr_channel_idx = metadata['conservation_pr_index'][0][0].item()
            x_low_original = metadata['lowres_conservation_pr'].to(D_x_t.device)
            physical_loss_pr = self._compute_physical_loss_pr(
                x_low_original, D_x_t, lat_hr
            ) * physics_weight
            del x_low_original
        else:
            physical_loss_pr = torch.zeros(sfm_loss.size(), device=D_x_t.device)
        
        # Specific humidity conservation
        if isinstance(metadata, dict) and 'lowres_conservation_hus_sfc' in metadata:
            self.hus_channel_idx = metadata['conservation_hus_sfc_index'][0][0].item()
            x_low_original = metadata['lowres_conservation_hus_sfc'].to(D_x_t.device)
            physical_loss_hus = self._compute_physical_loss_hus(
                x_low_original, D_x_t, lat_hr
            ) * physics_weight
            del x_low_original
        else:
            physical_loss_hus = torch.zeros(sfm_loss.size(), device=D_x_t.device)
        
        # ==================== SUPERSATURATION CONSTRAINT ====================
        
        # Get channel indices
        if isinstance(metadata, dict) and 'tas_channel_index' in metadata:
            self.tas_channel_idx = metadata['tas_channel_index'][0][0].item()
        elif isinstance(metadata, dict) and 'conservation_tas_index' in metadata:
            self.tas_channel_idx = metadata['conservation_tas_index'][0][0].item()
        else:
            self.tas_channel_idx = None
        
        if isinstance(metadata, dict) and 'pres_sfc_channel_index' in metadata:
            self.ps_channel_idx = metadata['pres_sfc_channel_index'][0][0].item()
        elif isinstance(metadata, dict) and 'conservation_pres_sfc_index' in metadata:
            self.ps_channel_idx = metadata['conservation_pres_sfc_index'][0][0].item()
        else:
            self.ps_channel_idx = None
        
        # Check if all required channels available
        supersat_channels_available = (
            self.tas_channel_idx is not None and 
            self.hus_channel_idx is not None and
            self.ps_channel_idx is not None
        )
        
        if self.enable_supersaturation_loss and supersat_channels_available:
            supersaturation_loss = self._compute_supersaturation_loss(D_x_t) * physics_weight
        else:
            supersaturation_loss = torch.zeros(sfm_loss.size(), device=D_x_t.device)
        
        del D_x_t
        
        return (
            sfm_loss, 
            encoder_loss, 
            physical_loss_pr, 
            physical_loss_hus,
            supersaturation_loss,
        )

class PISFMLoss:
    def __init__(
        self,
        encoder_loss_type: str = "l2",
        pr_mean_input: float = None,
        pr_std_input: float = None,
        pr_mean_output: float = None,
        pr_std_output: float = None,
        hus_mean_input: float = None,
        hus_std_input: float = None,
        hus_mean_output: float = None,
        hus_std_output: float = None,
        upsample_factor: int = None,
        divergence_penalty: bool = False,
        sigma_min: Union[List[float], float] = 0.002,
        sigma_data: float = 0.5,
        physics_downweight: bool = False,
        # NEW PARAMETERS:
        use_log_precipitation: bool = True,
        conservation_loss_mode: str = "l2",  # 'log', 'symmetric', 'relative', 'l2'
    ):
        self.use_log_precipitation = use_log_precipitation
        self.physics_downweight = physics_downweight
        self.encoder_loss_type = encoder_loss_type
        # self.encoder_loss_weight = encoder_loss_weight
        # self.physical_loss_weight = physical_loss_weight
        self.sigma_min = sigma_min
        self.sigma_data = sigma_data
        self.divergence_penalty = divergence_penalty
        # self.physical_loss_epsilon = physical_loss_epsilon

        if encoder_loss_type not in ["l1", "l2", None]:
            raise ValueError(
                f"encoder_loss_type should be one of ['l1', 'l2', None] not {encoder_loss_type}"
            )
        
        # Store latitude and loss mode
        self.conservation_loss_mode = conservation_loss_mode

        # Validate conservation_loss_mode
        if conservation_loss_mode not in ["log", "symmetric", "relative", "l2"]:
            raise ValueError(
                f"conservation_loss_mode should be one of ['log', 'symmetric', 'relative', 'l2'] "
                f"not {conservation_loss_mode}"
            )
        
        if any(x is None for x in [pr_mean_input, pr_std_input, 
                                     pr_mean_output, pr_std_output, hus_mean_input,
                                     hus_mean_output, hus_std_input, hus_std_output]):
            raise ValueError(
                "pr_mean_input, pr_std_input, pr_mean_output, " \
                "pr_std_output and hus_mean_input, hus_mean_output, hus_std_input, " \
                "hus_std_outputmust all be provided for physical loss computation"
            )
        
        if upsample_factor is None:
            raise ValueError("upsample_factor must be provided")
        
        self.pr_mean_input = pr_mean_input
        self.pr_std_input = pr_std_input
        self.pr_mean_output = pr_mean_output
        self.pr_std_output = pr_std_output
        self.hus_mean_input = hus_mean_input
        self.hus_mean_output = hus_mean_output
        self.hus_std_input = hus_std_input
        self.hus_std_output = hus_std_output
        self.upsample_factor = upsample_factor

    def _get_cos_weights(self, lat_hr: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Compute and cache cos(lat) weights for the high-res grid.
        
        Args:
            lat_hr: 1D tensor of latitude values in degrees [H_hr]
            device: torch device
            
        Returns:
            2D weight tensor [H_hr, W_hr] normalized for coarsening
        """
        lat_rad = torch.deg2rad(lat_hr.to(device))
        cos_weights_1d = torch.cos(lat_rad)  # [H_hr]
        # Expand to 2D (same weights for all longitudes)
        cos_weights_2d = cos_weights_1d.unsqueeze(1)  # [H_hr, 1] - will broadcast
        return cos_weights_2d

    def _cosine_weighted_coarsen(
        self,
        field_hr: torch.Tensor,
        lat_hr: torch.Tensor,
    ) -> torch.Tensor:
        """
        Coarsen a high-resolution field using cos(lat) area weighting.
        
        Args:
            field_hr: High-res field [B, C, H_hr, W_hr]
            lat_hr: 1D latitude array [H_hr] in degrees
            
        Returns:
            Coarsened field [B, C, H_lr, W_lr]
        """
        B, C, H_hr, W_hr = field_hr.shape
        factor = self.upsample_factor
        H_lr = H_hr // factor
        W_lr = W_hr // factor
        
        # Get cos(lat) weights
        cos_weights = self._get_cos_weights(lat_hr, field_hr.device)  # [H_hr, 1]
        # Reshape for block processing: [B, C, H_lr, factor, W_lr, factor]
        field_blocks = field_hr.view(B, C, H_lr, factor, W_lr, factor)
        
        # Reshape weights to match: [1, 1, H_lr, factor, 1, 1]
        weights_blocks = cos_weights.view(1, 1, H_lr, factor, 1, 1)
        
        # Weighted sum over the block dimensions (3 and 5)
        weighted_sum = (field_blocks * weights_blocks).sum(dim=(3, 5))  # [B, C, H_lr, W_lr]
        weight_sum = weights_blocks.sum(dim=(3, 5))  # [1, 1, H_lr, 1]
        
        # Account for longitude dimension (factor points per LR cell)
        weight_sum = weight_sum * factor  # Total weight per LR cell
        
        # Normalize
        coarsened = weighted_sum / weight_sum
        
        return coarsened

    def _denormalize_and_reverse_log(
        self, 
        normalized_logpr: torch.Tensor,
        mean: float,
        std: float,
        detach: bool = False  # CHANGE 1: Add option to detach for non-gradient paths
    ) -> torch.Tensor:
        """
        OPTIMIZATION: Added detach option to avoid building computation graph
        for tensors that don't need gradients (target values).
        """
        # CHANGE 2: Use in-place operations to reduce memory
        if detach:
            # For target (no gradients needed) - detach first
            logpr = normalized_logpr.detach().mul(std).add_(mean)
        else:
            # For prediction (needs gradients) - non-in-place to preserve graph
            logpr = normalized_logpr * std + mean
        
        # CHANGE 3: Combined exp and subtraction, then clamp in-place
        pr = torch.exp(logpr) -1e-5
        # pr = torch.clamp(pr,min=self.physical_loss_epsilon) # avoids calculating loss on no-precipitating cells
        
        # CHANGE 4: Delete intermediate to free memory
        del logpr
        
        return pr
    
    def _calculate_divergence(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        dx=0.5,
        dy=0.5
    )-> torch.Tensor:
        """
        Divergence 2D winds
        u, v: (B, 1, H, W) wind components
        TO DO: add denormalization to calculate div in physical space
        """
        # dv_dy = u[:, :, :, 1:] - u[:, :, :, :-1]
        # du_dx = v[:, :, 1:, :] - v[:, :, :-1, :]
        
        # # Trim to same size
        # divergence = du_dx[:, :, :-1, :] + dv_dy[:, :, :, :-1]
        # Central difference for interior points:
        div_vas = (v[:,:,2:, 1:-1] - v[:,:,:-2, 1:-1]) /(2*dy)
        div_uas = (u[:,:,1:-1, 2:] - u[:,:,1:-1, :-2]) /(2*dx)

        # Combine the two to get the total divergence:
        divergence = div_uas + div_vas
        # possibly add padding because central differences remove border cells
        return divergence
    
    def _compute_conservation_loss(
        self,
        pred_coarse: torch.Tensor,
        target_coarse: torch.Tensor,
        mode: str = None,
        mean: float = None,  # For l2 normalization
        std: float = None,   # For l2 normalization
    ) -> torch.Tensor:
        """
        Compute conservation loss with different scale-invariant options.
        """
        if mode is None:
            mode = self.conservation_loss_mode
        
        eps = 1e-5
        
        if mode == "log":
            log_pred = torch.log(pred_coarse.clamp(min=eps))
            log_target = torch.log(target_coarse.detach().clamp(min=eps))
            loss = F.mse_loss(log_pred, log_target, reduction="none").mean(dim=(1, 2, 3))
            
        # ... [keep other modes unchanged] ...
        
        elif mode == "l2":
            # NEW: Normalize to input scale for consistent loss magnitude
            if mean is not None and std is not None:
                pred_norm = (pred_coarse - mean) / std
                target_norm = (target_coarse.detach() - mean) / std
                loss = F.mse_loss(pred_norm, target_norm, reduction="none").mean(dim=(1, 2, 3))
                # loss = F.mse_loss(target_norm, pred_norm.detach(), reduction="mean")
            else:
                # Fallback to standard MSE
                loss = F.mse_loss(pred_coarse, target_coarse.detach(), reduction="none").mean(dim=(1, 2, 3))
        
        else:
            raise ValueError(f"Unknown conservation loss mode: {mode}")
        
        return loss
    
    def _compute_physical_loss_pr(  # Renamed from _compute_physical_loss_logpr
        self, 
        x_low: torch.Tensor, 
        D_x_t: torch.Tensor,
        lat_hr: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Calculate conservation loss for precipitation (log or linear space).
        """
        # Extract precipitation channel
        pr_D_x_t_norm = D_x_t.narrow(1, self.pr_channel_idx, 1)
        
        # ===== Transform based on mode =====
        if self.use_log_precipitation:
            # Log-space: denormalize and reverse log transform
            pr_x_low = self._denormalize_and_reverse_log(
                x_low, 
                self.pr_mean_input, 
                self.pr_std_input,
                detach=True
            )
            pr_D_x_t = self._denormalize_and_reverse_log(
                pr_D_x_t_norm, 
                self.pr_mean_output, 
                self.pr_std_output,
                detach=False
            )
        else:
            # Linear space: just denormalize
            pr_x_low = (x_low.detach() * self.pr_std_input) + self.pr_mean_input
            pr_D_x_t = (pr_D_x_t_norm * self.pr_std_output) + self.pr_mean_output
        
        del x_low, pr_D_x_t_norm
        
        # ===== Coarsen prediction =====
        if lat_hr is not None:
            pr_D_x_t_coarse = self._cosine_weighted_coarsen(pr_D_x_t, lat_hr)
        else:
            pr_D_x_t_coarse = F.avg_pool2d(
                pr_D_x_t, 
                kernel_size=self.upsample_factor,
                stride=self.upsample_factor
            )
        del pr_D_x_t

        if self.use_log_precipitation:
            #retransform back in coarse pr in log space
            pr_D_x_t_coarse = torch.log(pr_D_x_t_coarse + 1e-5)
            pr_x_low = torch.log(pr_x_low + 1e-5)

        # ===== Compute conservation loss =====
        physical_loss = self._compute_conservation_loss(
            pr_D_x_t_coarse, 
            pr_x_low,
            mode=self.conservation_loss_mode,
            mean=self.pr_mean_input,
            std=self.pr_std_input,
        )
        
        del pr_D_x_t_coarse, pr_x_low
        
        return physical_loss

    def _compute_physical_loss_hus(
        self, 
        x_low: torch.Tensor, 
        D_x_t: torch.Tensor,
        lat_hr: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Calculate conservation loss for specific humidity using cos(lat) weighted coarsening.
        
        Args:
            x_low: Original LR field in normalized space [B, 1, H_low, W_low]
            D_x_t: Predicted HR field (all channels) [B, C, H, W]
            lat_hr: 1D latitude array [H] in degrees
        """
        # Extract humidity channel from prediction
        hus_D_x_t = D_x_t.narrow(1, self.hus_channel_idx, 1)  # [B, 1, H, W]
        
        # ===== Transform target to physical space =====
        hus_x_low = (x_low.detach() * self.hus_std_input) + self.hus_mean_input
        del x_low
        
        # ===== Transform prediction to physical space =====
        hus_D_x_t_phys = (hus_D_x_t * self.hus_std_output) + self.hus_mean_output  # [B, 1, H, W]
        
        # ===== Coarsen prediction using cos(lat) weighting =====
        if lat_hr is not None:
            hus_D_x_t_coarse = self._cosine_weighted_coarsen(hus_D_x_t_phys, lat_hr)
        else:
            hus_D_x_t_coarse = F.avg_pool2d(
                hus_D_x_t_phys, 
                kernel_size=self.upsample_factor,
                stride=self.upsample_factor,
            )
        del hus_D_x_t_phys
        
        # ===== Compute conservation loss =====
        # Use 'symmetric' mode for humidity (more stable near small values)
        physical_loss = self._compute_conservation_loss(
            hus_D_x_t_coarse, 
            hus_x_low,
            mode=self.conservation_loss_mode,  # Best for humidity
            mean=self.hus_mean_input,
            std=self.hus_std_input,
        )
        
        del hus_D_x_t_coarse, hus_x_low
        
        return physical_loss

    def __call__(
        self,
        denoiser_net: torch.nn.Module,
        encoder_net: torch.nn.Module,
        img_clean: torch.Tensor,
        img_lr: torch.Tensor,
        metadata: dict = None,
    ):
        """
        OPTIMIZATIONS:
        1. Reuse variables instead of creating new ones
        2. Delete intermediates immediately
        3. Use narrow/views instead of copies
        4. Detach where gradients not needed
        """
        # Get sigma_max
        if isinstance(denoiser_net, torch.nn.parallel.DistributedDataParallel):
            sigma_max_per_channel = denoiser_net.module.get_sigma_max().to(
                device=img_clean.device
            )
        else:
            sigma_max_per_channel = denoiser_net.get_sigma_max().to(
                device=img_clean.device
            )

        # Clamp to min value
        if not isinstance(self.sigma_min, float) and len(self.sigma_min) > 1:
            sigma_max_per_channel = torch.maximum(
                sigma_max_per_channel,
                torch.tensor(self.sigma_min, device=img_clean.device),
            )
            sigma_max = 1.0
        else:
            sigma_max = torch.maximum(
                sigma_max_per_channel,
                torch.tensor(self.sigma_min, device=img_clean.device),
            )[0]

        # Sample noise level
        rnd_uniform = torch.rand([img_clean.shape[0], 1, 1, 1], device=img_clean.device)
        sampled_sigma = rnd_uniform * sigma_max
        del rnd_uniform  # CHANGE 13: Free immediately
        
        weight = (sampled_sigma**2 + self.sigma_data**2) / (
            sampled_sigma * self.sigma_data
        ) ** 2

        # CHANGE 14: Use cat with out parameter if possible, or delete x_tot after use
        x_tot = torch.cat((img_clean, img_lr), dim=1)
        
        # CHANGE 15: Use narrow instead of slicing to create views (no copy)
        x_1 = x_tot.narrow(1, 0, img_clean.shape[1])  # target (high-res)
        x_low = x_tot.narrow(1, img_clean.shape[1], img_lr.shape[1])  # low-res input

        # Encode low resolution data
        if isinstance(encoder_net, SongUNetPosEmbd) or (
            isinstance(encoder_net, nn.parallel.DistributedDataParallel)
            and isinstance(encoder_net.module, SongUNetPosEmbd)
        ):
            x_0 = encoder_net(x_low, noise_labels=torch.tensor([0]), class_labels=None)
        else:
            x_0 = encoder_net(x_low)

        # Convert sigma to time
        time = 1 - sampled_sigma / sigma_max

        # Create noisy interpolation
        x_t = ((1 - time) * x_0) + (time * x_1)
        
        if not isinstance(self.sigma_min, float) and len(self.sigma_min) > 1:
            sigma_t = (
                sigma_max_per_channel.unsqueeze(0).unsqueeze(2).unsqueeze(2)
                * sampled_sigma
            )
        else:
            sigma_t = sampled_sigma
            
        # CHANGE 16: Generate noise and add in-place if possible
        noise = torch.randn_like(x_0)
        x_t_noisy = x_t.add(noise * sigma_t)
        del noise, x_t  # CHANGE 17: Free intermediates

        # Denoiser prediction
        D_x_t = denoiser_net(
            x=x_t_noisy,
            sigma=sampled_sigma,
            condition=x_low,
        )
        
        # CHANGE 18: Delete x_t_noisy after prediction
        del x_t_noisy

        # Time weighting function (inlined to avoid function call overhead)
        # def time_weight(t): return 1

        # CHANGE 19: Compute SFM loss and reduce immediately
        # Single-pass: weight * ((D_x_t - x_1)^2).mean
        sfm_loss = (weight * ((D_x_t - x_1) ** 2)).mean(dim=(1,2,3))
        
        # CHANGE 20: Delete weight after use
        del weight

        # Compute encoder loss
        if self.encoder_loss_type == "l1":
            encoder_loss = F.l1_loss(x_1, x_0, reduction="none").mean(dim=(1,2,3))
        elif self.encoder_loss_type == "l2":
            encoder_loss = F.mse_loss(x_1, x_0, reduction="none").mean(dim=(1,2,3))
        elif self.encoder_loss_type is None:
            encoder_loss = torch.zeros_like(sfm_loss)
        
        # The higher sampled_sigma the less physics conservation is penalized
        if self.physics_downweight:
            physics_weight = (1 - sampled_sigma.squeeze() / sigma_max)
        else:
            physics_weight = 1.
        # Get latitude from metadata
        lat_hr = None
        if isinstance(metadata, dict) and 'lat_hr' in metadata:
            lat_hr_data = metadata['lat_hr']
            # Convert to tensor if needed
            if isinstance(lat_hr_data, torch.Tensor):
                lat_hr = lat_hr_data.to(device=D_x_t.device, dtype=D_x_t.dtype)
            else:
                lat_hr = torch.tensor(lat_hr_data, device=D_x_t.device, dtype=D_x_t.dtype)
            # Handle batched lat_hr: take first sample since it's the same for all
            if lat_hr.dim() > 1:
                lat_hr = lat_hr[0]  # [B, H_hr] -> [H_hr]

        # Precipitation conservation loss
        if isinstance(metadata, dict) and 'lowres_conservation_logpr' in metadata:
            self.pr_channel_idx = metadata['conservation_logpr_index'][0][0].item()
            x_low_original = metadata['lowres_conservation_logpr'].to(D_x_t.device)
            physical_loss_pr = self._compute_physical_loss_pr(x_low_original, D_x_t, lat_hr)*physics_weight
            del x_low_original
        elif isinstance(metadata, dict) and 'lowres_conservation_pr' in metadata:
            self.pr_channel_idx = metadata['conservation_pr_index'][0][0].item()
            x_low_original = metadata['lowres_conservation_pr'].to(D_x_t.device)
            physical_loss_pr = self._compute_physical_loss_pr(x_low_original, D_x_t, lat_hr)*physics_weight
            del x_low_original
        else:
            physical_loss_pr = torch.zeros(sfm_loss.size(), device=D_x_t.device)
        
        # Specific humidity conservation loss
        if isinstance(metadata, dict) and 'lowres_conservation_hus_sfc' in metadata:
            self.hus_channel_idx = metadata['conservation_hus_sfc_index'][0][0].item()
            x_low_original = metadata['lowres_conservation_hus_sfc'].to(D_x_t.device)
            physical_loss_hus = self._compute_physical_loss_hus(x_low_original, D_x_t, lat_hr)*physics_weight
            del x_low_original
        else:
            physical_loss_hus = torch.zeros(sfm_loss.size(), device=D_x_t.device)    
        # physical_loss = 0.5*physical_loss_pr +  0.5*physical_loss_hus # + 0.15*physical_loss_wind
        #physical_loss = physical_loss_hus + physical_loss_pr
        # CHANGE 23: Delete D_x_t after computing physical loss
        del D_x_t
        
        # Return unweighted losses for ConFIG
        return sfm_loss, encoder_loss, physical_loss_pr, physical_loss_hus

class SFMLossConFIG:
    """
    Loss function corresponding to Stochastic Flow matching

    Parameters
    ----------
    encoder_loss_type: str
        Type of loss to use ["l1", "l2", None]
    encoder_loss_weight: float
        Regularizer loss weights, by defaults 0.1.
    sigma_min: Union[List[float], float]
        Minimum value of noise sigma, default 2e-3
        Protects against values near zero that result in loss explosion.
    sigma_data: float
        EDM weighting, default 0.5
    """

    def __init__(
        self,
        encoder_loss_type: str = "l2",
        encoder_loss_weight: float = 0.1,
        sigma_min: Union[List[float], float] = 0.002,
        sigma_data: float = 0.5,
    ):
        """
        Loss function corresponding to Stochastic Flow matching

        Parameters
        ----------
        encoder_loss_type: str, optional
            Type of loss to use ["l1", "l2", None], defaults to 'l2'
        encoder_loss_weight: float, optional
            Regularizer loss weights, by defaults 0.1.
        sigma_min: Union[List[float], float], optional
            Minimum value of noise sigma, default 2e-3
            Protects against values near zero that result in loss explosion.
        sigma_data: float, optional
            EDM weighting, default 0.5
        """
        self.encoder_loss_type = encoder_loss_type
        self.encoder_loss_weight = encoder_loss_weight
        self.sigma_min = sigma_min
        self.sigma_data = sigma_data

        if encoder_loss_type not in ["l1", "l2", None]:
            raise ValueError(
                f"encoder_loss_type should be one of ['l1', 'l2', None] not {encoder_loss_type}"
            )

    def __call__(
        self,
        denoiser_net: torch.nn.Module,
        encoder_net: torch.nn.Module,
        img_clean: torch.Tensor,
        img_lr: torch.Tensor,
    ):
        """
        Calculate the loss for corresponding to stochastic flow matching

        Parameters
        ----------
            denoiser_net: torch.Tensor
                The denoiser network making the predictions
            encoder_net: torch.Tensor
                The encoder network making the predictions
            img_clean: torch.Tensor
                Input images (high resolution) to the neural network.
            img_lr: torch.Tensor
                Input images (low resolution) to the neural network.
        Returns
        -------
            List of torch.Tensor
            A tensor representing the loss of the sfm and the encoder calculated based on the flow matching
            encoder and denoiser networks
        """
        # uniformly samples from 0 to 1 in torch
        if isinstance(denoiser_net, torch.nn.parallel.DistributedDataParallel):
            sigma_max_per_channel = denoiser_net.module.get_sigma_max().to(
                device=img_clean.device
            )
        else:
            sigma_max_per_channel = denoiser_net.get_sigma_max().to(
                device=img_clean.device
            )

        # clamp to min value
        if not isinstance(self.sigma_min, float) and len(self.sigma_min) > 1:
            sigma_max_per_channel = torch.maximum(
                sigma_max_per_channel,
                torch.tensor(self.sigma_min, device=img_clean.device),
            )
            # Normalize from 0 to 1
            sigma_max = 1.0
        else:
            # just use the first value, ignore the rest
            sigma_max = torch.maximum(
                sigma_max_per_channel,
                torch.tensor(self.sigma_min, device=img_clean.device),
            )[0]

        rnd_uniform = torch.rand([img_clean.shape[0], 1, 1, 1], device=img_clean.device)

        sampled_sigma = rnd_uniform * sigma_max
        weight = (sampled_sigma**2 + self.sigma_data**2) / (
            sampled_sigma * self.sigma_data
        ) ** 2

        # augment for conditional generaiton
        x_tot = torch.cat((img_clean, img_lr), dim=1)

        x_1 = x_tot[:, : img_clean.shape[1], :, :]  # x_1 - target
        x_low = x_tot[:, img_clean.shape[1] :, :, :]  # x_low - upsampled ERA5

        # encode the low resolution data x_low to x_0
        # check same if encoder_net is in distributed data parallel

        if isinstance(encoder_net, SongUNetPosEmbd) or (
            isinstance(encoder_net, nn.parallel.DistributedDataParallel)
            and isinstance(encoder_net.module, SongUNetPosEmbd)
        ):
            x_0 = encoder_net(x_low, noise_labels=torch.tensor([0]), class_labels=None)
        else:
            x_0 = encoder_net(x_low)

        # convert sigma to time
        # sampled_sigma = (1-t)*sigma_max
        time = 1 - sampled_sigma / sigma_max  # this is the time from 1 to 0

        # we don't subtract x_0, this will be done in the sampler
        x_t = ((1 - time) * x_0) + (time * x_1)
        if not isinstance(self.sigma_min, float) and len(self.sigma_min) > 1:
            sigma_t = (
                sigma_max_per_channel.unsqueeze(0).unsqueeze(2).unsqueeze(2)
                * sampled_sigma
            )
        else:
            sigma_t = sampled_sigma
        x_t_noisy = x_t + torch.randn_like(x_0) * sigma_t

        D_x_t = denoiser_net(
            x=x_t_noisy,
            sigma=sampled_sigma,
            condition=x_low,
        )
        # time_weight = lambda t: 1/(1 - torch.clamp(t, 0.9))
        # time_weight = lambda t: 1
        def time_weight(t):
            return 1

        sfm_loss = weight * ((time_weight(time) * (D_x_t - x_1)) ** 2)

        if self.encoder_loss_type == "l1":
            encoder_loss = F.l1_loss(x_1, x_0, reduction="none")
            weighted_encoder_loss = self.encoder_loss_weight * encoder_loss
        elif self.encoder_loss_type == "l2":
            encoder_loss = F.mse_loss(x_1, x_0, reduction="none")
            weighted_encoder_loss = self.encoder_loss_weight * encoder_loss
        elif self.encoder_loss_type is None:
            encoder_loss = torch.tensor(
                0.0
            )  # This covers the case where there is no encoder_loss
            weighted_encoder_loss = torch.tensor(0.0)
        #Unweighted loss for ConFIG
        return sfm_loss, encoder_loss

class SFMLoss:
    """
    Loss function corresponding to Stochastic Flow matching

    Parameters
    ----------
    encoder_loss_type: str
        Type of loss to use ["l1", "l2", None]
    encoder_loss_weight: float
        Regularizer loss weights, by defaults 0.1.
    sigma_min: Union[List[float], float]
        Minimum value of noise sigma, default 2e-3
        Protects against values near zero that result in loss explosion.
    sigma_data: float
        EDM weighting, default 0.5
    """

    def __init__(
        self,
        encoder_loss_type: str = "l2",
        encoder_loss_weight: float = 0.1,
        sigma_min: Union[List[float], float] = 0.002,
        sigma_data: float = 0.5,
    ):
        """
        Loss function corresponding to Stochastic Flow matching

        Parameters
        ----------
        encoder_loss_type: str, optional
            Type of loss to use ["l1", "l2", None], defaults to 'l2'
        encoder_loss_weight: float, optional
            Regularizer loss weights, by defaults 0.1.
        sigma_min: Union[List[float], float], optional
            Minimum value of noise sigma, default 2e-3
            Protects against values near zero that result in loss explosion.
        sigma_data: float, optional
            EDM weighting, default 0.5
        """
        self.encoder_loss_type = encoder_loss_type
        self.encoder_loss_weight = encoder_loss_weight
        self.sigma_min = sigma_min
        self.sigma_data = sigma_data

        if encoder_loss_type not in ["l1", "l2", None]:
            raise ValueError(
                f"encoder_loss_type should be one of ['l1', 'l2', None] not {encoder_loss_type}"
            )

    def __call__(
        self,
        denoiser_net: torch.nn.Module,
        encoder_net: torch.nn.Module,
        img_clean: torch.Tensor,
        img_lr: torch.Tensor,
    ):
        """
        Calculate the loss for corresponding to stochastic flow matching

        Parameters
        ----------
            denoiser_net: torch.Tensor
                The denoiser network making the predictions
            encoder_net: torch.Tensor
                The encoder network making the predictions
            img_clean: torch.Tensor
                Input images (high resolution) to the neural network.
            img_lr: torch.Tensor
                Input images (low resolution) to the neural network.
        Returns
        -------
            torch.Tensor
            A tensor representing the combined loss calculated based on the flow matching
            encoder and denoiser networks
        """
        # uniformly samples from 0 to 1 in torch
        if isinstance(denoiser_net, torch.nn.parallel.DistributedDataParallel):
            sigma_max_per_channel = denoiser_net.module.get_sigma_max().to(
                device=img_clean.device
            )
        else:
            sigma_max_per_channel = denoiser_net.get_sigma_max().to(
                device=img_clean.device
            )

        # clamp to min value
        if not isinstance(self.sigma_min, float) and len(self.sigma_min) > 1:
            sigma_max_per_channel = torch.maximum(
                sigma_max_per_channel,
                torch.tensor(self.sigma_min, device=img_clean.device),
            )
            # Normalize from 0 to 1
            sigma_max = 1.0
        else:
            # just use the first value, ignore the rest
            sigma_max = torch.maximum(
                sigma_max_per_channel,
                torch.tensor(self.sigma_min, device=img_clean.device),
            )[0]

        rnd_uniform = torch.rand([img_clean.shape[0], 1, 1, 1], device=img_clean.device)

        sampled_sigma = rnd_uniform * sigma_max
        weight = (sampled_sigma**2 + self.sigma_data**2) / (
            sampled_sigma * self.sigma_data
        ) ** 2

        # augment for conditional generaiton
        x_tot = torch.cat((img_clean, img_lr), dim=1)

        x_1 = x_tot[:, : img_clean.shape[1], :, :]  # x_1 - target
        x_low = x_tot[:, img_clean.shape[1] :, :, :]  # x_low - upsampled ERA5

        # encode the low resolution data x_low to x_0
        # check same if encoder_net is in distributed data parallel

        if isinstance(encoder_net, SongUNetPosEmbd) or (
            isinstance(encoder_net, nn.parallel.DistributedDataParallel)
            and isinstance(encoder_net.module, SongUNetPosEmbd)
        ):
            x_0 = encoder_net(x_low, noise_labels=torch.tensor([0]), class_labels=None)
        else:
            x_0 = encoder_net(x_low)

        # convert sigma to time
        # sampled_sigma = (1-t)*sigma_max
        time = 1 - sampled_sigma / sigma_max  # this is the time from 1 to 0

        # we don't subtract x_0, this will be done in the sampler
        x_t = ((1 - time) * x_0) + (time * x_1)
        if not isinstance(self.sigma_min, float) and len(self.sigma_min) > 1:
            sigma_t = (
                sigma_max_per_channel.unsqueeze(0).unsqueeze(2).unsqueeze(2)
                * sampled_sigma
            )
        else:
            sigma_t = sampled_sigma
        x_t_noisy = x_t + torch.randn_like(x_0) * sigma_t

        D_x_t = denoiser_net(
            x=x_t_noisy,
            sigma=sampled_sigma,
            condition=x_low,
        )
        # time_weight = lambda t: 1/(1 - torch.clamp(t, 0.9))
        # time_weight = lambda t: 1
        def time_weight(t):
            return 1

        sfm_loss = weight * ((time_weight(time) * (D_x_t - x_1)) ** 2)

        if self.encoder_loss_type == "l1":
            encoder_loss = F.l1_loss(x_1, x_0, reduction="none")
            weighted_encoder_loss = self.encoder_loss_weight * encoder_loss
        elif self.encoder_loss_type == "l2":
            encoder_loss = F.mse_loss(x_1, x_0, reduction="none")
            weighted_encoder_loss = self.encoder_loss_weight * encoder_loss
        elif self.encoder_loss_type is None:
            encoder_loss = torch.tensor(
                0.0
            )  # This covers the case where there is no encoder_loss
            weighted_encoder_loss = torch.tensor(0.0)

        return sfm_loss + weighted_encoder_loss


class SFMEncoderLoss:
    """
    Loss function corresponding to Stochastic Flow matching for the encoder portion

    Parameters
    ----------
    encoder_loss_type: str
        Type of loss to use ["l1", "l2", None]
    """

    def __init__(self, encoder_loss_type: str = "l2", **kwargs):
        if encoder_loss_type not in ["l1", "l2"]:
            raise ValueError(
                f"encoder_loss_type should be either l1 or l2 not {encoder_loss_type}"
            )
        self.encoder_loss_type = encoder_loss_type

    def __call__(
        self,
        denoiser_net: torch.nn.Module,
        encoder_net: torch.nn.Module,
        img_clean: torch.Tensor,
        img_lr: torch.Tensor,
    ):
        """
        Calculate the loss for the enoder used in stochastic flow matching

        Parameters
        ----------
        models: [torch.Tensor, torch.Tensor]
            The denoiser and encoder networks making the predictions
            Stored as [denoiser, encoder]
        img_clean: torch.Tensor
            Input images (high resolution) to the neural network.
        img_lr: torch.Tensor
            Input images (low resolution) to the neural network.

        Returns
        -------
            torch.Tensor
            A tensor representing the loss calculated based on the encoder's
            predictions
        """
        x_1 = img_clean
        x_low = img_lr

        if isinstance(encoder_net, SongUNetPosEmbd) or (
            isinstance(encoder_net, nn.parallel.DistributedDataParallel)
            and isinstance(encoder_net.module, SongUNetPosEmbd)
        ):
            x_0 = encoder_net(x_low, noise_labels=torch.tensor([0]), class_labels=None)
        else:
            x_0 = encoder_net(x_low)

        if self.encoder_loss_type == "l1":
            encoder_loss = F.l1_loss(x_1, x_0, reduction="none")
        elif self.encoder_loss_type == "l2":
            encoder_loss = F.mse_loss(x_1, x_0, reduction="none")

        return encoder_loss
