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

import torch
import torch.nn as nn
import torch.nn.functional as F

from physicsnemo.models.diffusion import SongUNetPosEmbd

class PISFMLossConFIG:
    """
    Loss function for Stochastic Flow Matching with Physics-Informed constraint.
    
    Includes a physical loss term that ensures conservation of total precipitation
    over the domain. Accounts for the fact that x_low has been upsampled (which doesn't
    conserve mass) and that x_low and D_x_t use different normalization statistics.
    
    The physical loss is normalized to have similar magnitude to other losses,
    which is critical for gradient surgery methods like ConFIG.
    
    Parameters
    ----------
    encoder_loss_type: str
        Type of loss to use ["l1", "l2", None]
    encoder_loss_weight: float
        Regularizer loss weights, by defaults 0.1.
    physical_loss_weight: float
        Weight for the physical conservation loss, by default 1.0.
    logpr_channel_idx: int
        Index of the log precipitation channel (0-indexed), by default 3 (4th channel).
    logpr_mean_input: float
        Mean value used for normalizing log precipitation in INPUT data.
    logpr_std_input: float
        Standard deviation used for normalizing log precipitation in INPUT data.
    logpr_mean_output: float
        Mean value used for normalizing log precipitation in OUTPUT data.
    logpr_std_output: float
        Standard deviation used for normalizing log precipitation in OUTPUT data.
    upsample_factor: int
        The factor by which low-res is upsampled (e.g., 2, 4, 8).
    physical_loss_type: str
        How to compute physical loss: "relative" (default), "absolute", or "normalized"
        "relative" multiplies by 100 before squaring to get percentage-scale errors
    physical_loss_epsilon: float
        Small constant to avoid division by zero in relative loss, default 1e-6
    sigma_min: Union[List[float], float]
        Minimum value of noise sigma, default 2e-3
    sigma_data: float
        EDM weighting, default 0.5
    """

    def __init__(
        self,
        encoder_loss_type: str = "l2",
        encoder_loss_weight: float = 0.1,
        physical_loss_weight: float = 1.0,
        logpr_channel_idx: int = 3,
        logpr_mean_input: float = None,
        logpr_std_input: float = None,
        logpr_mean_output: float = None,
        logpr_std_output: float = None,
        upsample_factor: int = None,
        physical_loss_type: str = "relative",
        physical_loss_epsilon: float = 1e-6,
        sigma_min: Union[List[float], float] = 0.002,
        sigma_data: float = 0.5,
    ):
        """
        Loss function for Stochastic Flow Matching with Physics-Informed constraint.
        
        Parameters
        ----------
        encoder_loss_type: str, optional
            Type of loss to use ["l1", "l2", None], defaults to 'l2'
        encoder_loss_weight: float, optional
            Regularizer loss weights, by defaults 0.1.
        physical_loss_weight: float, optional
            Weight for the physical conservation loss, by default 1.0.
        logpr_channel_idx: int, optional
            Index of the log precipitation channel (0-indexed), by default 3 (4th channel).
        logpr_mean_input: float
            Mean value for INPUT log precipitation normalization. Must be provided.
        logpr_std_input: float
            Std dev for INPUT log precipitation normalization. Must be provided.
        logpr_mean_output: float
            Mean value for OUTPUT log precipitation normalization. Must be provided.
        logpr_std_output: float
            Std dev for OUTPUT log precipitation normalization. Must be provided.
        upsample_factor: int
            The upsampling factor (e.g., 2, 4, 8). Must be provided.
        physical_loss_type: str, optional
            Type of physical loss: "relative" (% error), "absolute", or "normalized"
            Defaults to "relative" which multiplies by 100 for proper magnitude with ConFIG
        physical_loss_epsilon: float, optional
            Small constant for numerical stability in relative loss, default 1e-6
        sigma_min: Union[List[float], float], optional
            Minimum value of noise sigma, default 2e-3
        sigma_data: float, optional
            EDM weighting, default 0.5
        """
        self.encoder_loss_type = encoder_loss_type
        self.encoder_loss_weight = encoder_loss_weight
        self.physical_loss_weight = physical_loss_weight
        self.logpr_channel_idx = logpr_channel_idx
        self.sigma_min = sigma_min
        self.sigma_data = sigma_data
        self.physical_loss_type = physical_loss_type
        self.physical_loss_epsilon = physical_loss_epsilon

        if encoder_loss_type not in ["l1", "l2", None]:
            raise ValueError(
                f"encoder_loss_type should be one of ['l1', 'l2', None] not {encoder_loss_type}"
            )
        
        if physical_loss_type not in ["relative", "absolute", "normalized"]:
            raise ValueError(
                f"physical_loss_type should be one of ['relative', 'absolute', 'normalized'] not {physical_loss_type}"
            )
        
        if any(x is None for x in [logpr_mean_input, logpr_std_input, 
                                     logpr_mean_output, logpr_std_output]):
            raise ValueError(
                "logpr_mean_input, logpr_std_input, logpr_mean_output, and "
                "logpr_std_output must all be provided for physical loss computation"
            )
        
        if upsample_factor is None:
            raise ValueError("upsample_factor must be provided")
        
        self.logpr_mean_input = logpr_mean_input
        self.logpr_std_input = logpr_std_input
        self.logpr_mean_output = logpr_mean_output
        self.logpr_std_output = logpr_std_output
        self.upsample_factor = upsample_factor
        
        # Bilinear upsampling approximately multiplies sum by factor^2
        self.mass_correction_factor = upsample_factor ** 2

    def _denormalize_and_reverse_log(
        self, 
        normalized_logpr: torch.Tensor,
        mean: float,
        std: float
    ) -> torch.Tensor:
        """
        Denormalize log precipitation and reverse the log transformation.
        
        Parameters
        ----------
        normalized_logpr: torch.Tensor
            Normalized log precipitation values
        mean: float
            Mean used for normalization
        std: float
            Standard deviation used for normalization
            
        Returns
        -------
        torch.Tensor
            Precipitation values in physical units
        """
        # Denormalize: logpr = normalized_logpr * std + mean
        logpr = normalized_logpr * std + mean
        
        # Reverse log transformation: pr = clip(exp(logpr) - 1e-5, 0, None)
        pr = torch.clamp(torch.exp(logpr) - 1e-5, min=0.0)
        
        return pr

    def _compute_physical_loss_logpr(
        self, 
        x_low: torch.Tensor, 
        D_x_t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute physical loss based on precipitation conservation.
        
        The loss is computed to have similar magnitude to other losses (O(1))
        which is critical for gradient surgery methods like ConFIG.
        
        Parameters
        ----------
        x_low: torch.Tensor
            Low resolution input (ALREADY UPSAMPLED), shape [B, C, H, W]
            Uses INPUT normalization statistics
        D_x_t: torch.Tensor
            Denoiser network output (high-res prediction), shape [B, C, H, W]
            Uses OUTPUT normalization statistics
            
        Returns
        -------
        torch.Tensor
            Physical loss (scalar per batch item), normalized to O(1) magnitude
        """
        # Extract log precipitation channel
        logpr_x_low = x_low[:, self.logpr_channel_idx:self.logpr_channel_idx+1, :, :]  # [B, 1, H, W]
        logpr_D_x_t = D_x_t[:, self.logpr_channel_idx:self.logpr_channel_idx+1, :, :]  # [B, 1, H, W]
        
        # Denormalize using DIFFERENT stats for input vs output
        pr_x_low = self._denormalize_and_reverse_log(
            logpr_x_low, 
            self.logpr_mean_input, 
            self.logpr_std_input
        )  # [B, 1, H, W]
        
        pr_D_x_t = self._denormalize_and_reverse_log(
            logpr_D_x_t, 
            self.logpr_mean_output, 
            self.logpr_std_output
        )  # [B, 1, H, W]
        
        # Sum precipitation over spatial domain
        sum_pr_x_low = torch.sum(pr_x_low, dim=(1, 2, 3))  # [B]
        sum_pr_D_x_t = torch.sum(pr_D_x_t, dim=(1, 2, 3))  # [B]
        
        # Account for upsampling: the original low-res sum
        sum_pr_original_low_res = sum_pr_x_low #/ self.mass_correction_factor
        # print(f"Sum of low res {sum_pr_original_low_res}")
        # print(f"Sum of high res {sum_pr_D_x_t}")
        # Compute physical loss based on type
        if self.physical_loss_type == "relative":
            # Relative error as PERCENTAGE: multiply by 100 BEFORE squaring
            # This ensures O(1) - O(100) magnitude similar to other losses
            relative_error = (sum_pr_D_x_t - sum_pr_original_low_res) / (
                torch.abs(sum_pr_original_low_res) + self.physical_loss_epsilon
            )
            physical_loss = (relative_error) ** 2  # [B]
            
            # Alternative: Use absolute value instead of squaring
            # physical_loss = torch.abs(relative_error) * 100.0  # [B]
            # print(physical_loss)
        elif self.physical_loss_type == "normalized":
            # Normalize by the mean absolute sum to get O(1) magnitude
            # Computed as running statistic or use target sum as proxy
            scale = torch.abs(sum_pr_original_low_res).mean() + self.physical_loss_epsilon
            physical_loss = (
                (sum_pr_D_x_t - sum_pr_original_low_res) / scale
            ) ** 2  # [B]
            
        else:  # "absolute"
            # Raw absolute difference (might be very small!)
            # Only use this if you're sure the magnitudes are appropriate
            physical_loss = (sum_pr_D_x_t - sum_pr_original_low_res) ** 2  # [B]
        
        return physical_loss

    def __call__(
        self,
        denoiser_net: torch.nn.Module,
        encoder_net: torch.nn.Module,
        img_clean: torch.Tensor,
        img_lr: torch.Tensor,
    ):
        """
        Calculate the loss corresponding to stochastic flow matching with physical constraint.

        Parameters
        ----------
        denoiser_net: torch.nn.Module
            The denoiser network making the predictions
        encoder_net: torch.nn.Module
            The encoder network making the predictions
        img_clean: torch.Tensor
            Input images (high resolution) to the neural network.
        img_lr: torch.Tensor
            Input images (low resolution, ALREADY UPSAMPLED) to the neural network.
            
        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A tuple of three tensors: (sfm_loss, encoder_loss, physical_loss)
            All are unweighted losses for use with ConFIG.
            Physical loss is normalized to have O(1) magnitude.
        """
        # Get sigma_max from denoiser network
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

        # Sample noise level uniformly
        rnd_uniform = torch.rand([img_clean.shape[0], 1, 1, 1], device=img_clean.device)
        sampled_sigma = rnd_uniform * sigma_max
        weight = (sampled_sigma**2 + self.sigma_data**2) / (
            sampled_sigma * self.sigma_data
        ) ** 2

        # Prepare data
        x_tot = torch.cat((img_clean, img_lr), dim=1)
        x_1 = x_tot[:, : img_clean.shape[1], :, :]  # target (high-res)
        x_low = x_tot[:, img_clean.shape[1] :, :, :]  # low-res input (upsampled)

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
        x_t_noisy = x_t + torch.randn_like(x_0) * sigma_t

        # Denoiser prediction
        D_x_t = denoiser_net(
            x=x_t_noisy,
            sigma=sampled_sigma,
            condition=x_low,
        )

        # Time weighting function
        def time_weight(t):
            return 1

        # Compute SFM loss
        sfm_loss = weight * ((time_weight(time) * (D_x_t - x_1)) ** 2)

        # Compute encoder loss
        if self.encoder_loss_type == "l1":
            encoder_loss = F.l1_loss(x_1, x_0, reduction="none")
        elif self.encoder_loss_type == "l2":
            encoder_loss = F.mse_loss(x_1, x_0, reduction="none")
        elif self.encoder_loss_type is None:
            encoder_loss = torch.zeros_like(sfm_loss)
        
        # Compute physical loss (precipitation conservation)
        physical_loss_values = self._compute_physical_loss_logpr(x_low, D_x_t)  # [B]
        # Expand dimensions to match other losses: [B] -> [B, 1, 1, 1]
        physical_loss = physical_loss_values.view(-1, 1, 1, 1).expand_as(sfm_loss)

        # Return unweighted losses for ConFIG
        # Physical loss is already normalized to have similar magnitude
        return sfm_loss, encoder_loss, physical_loss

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
