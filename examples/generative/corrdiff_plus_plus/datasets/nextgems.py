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

import datetime
import json
import math
from typing import List, Tuple, Union

import numpy as np
from numba import jit, prange
import xarray as xr

from physicsnemo.utils.generative import convert_datetime_to_cftime

from .base import ChannelMetadata, DownscalingDataset

class NEXTGEMSDataset(DownscalingDataset):
    """Reader for NEXTGEMS dataset used for CorrDiff++."""

    def __init__(
        self,
        data_path: str,
        stats_path: str,
        input_variables: Union[List[str], None] = None,
        output_variables: Union[List[str], None] = None,
        invariant_variables: Union[List[str], None] = None,
        conservation_variables: Union[List[str], None] = None,  # NEW: variables to conserve
        in_channels: Union[List[str], None] = None,
        out_channels: Union[List[str], None] = None,
        img_shape_x: int = None,
        img_shape_y: int = None,
        add_grid: bool = True,
        ds_factor: int = None,
        min_path: str = None,
        max_path: str = None,
        global_means_path: str = None,
        global_stds_path: str = None,
        train: bool = False,
        all_times: bool = True
    ):
        # load data
        (self.input, self.input_variables) = _load_dataset(
            data_path, "input", input_variables
        )
        (self.output, self.output_variables) = _load_dataset(
            data_path, "output", output_variables
        )
        (self.invariants, self.invariant_variables) = _load_dataset(
            data_path, "invariant", invariant_variables, stack_axis=0
        )

        # Load original low-res fields for conservation variables
        self.conservation_variables = conservation_variables if conservation_variables else []
        if self.conservation_variables:
            (self.conservation_lowres, self.conservation_var_names) = _load_dataset(
                data_path, "input", conservation_variables
            )
        else:
            self.conservation_lowres = None
            self.conservation_var_names = []

        # load temporal and spatial coordinates
        with xr.open_dataset(data_path) as ds:
            self.times = np.array(ds["time"])
            self.coords = np.array(ds["coord"])
        if "y_hr" in ds:
            self.lat_hr = np.array(ds["y_hr"])
        self.img_shape = self.output.shape[-2:]
        self.upsample_factor = self.output.shape[-1] // self.input.shape[-1]

        # load normalization stats
        with open(stats_path, "r") as f:
            stats = json.load(f)
        (input_mean, input_std) = _load_stats(stats, self.input_variables, "input")
        (inv_mean, inv_std) = _load_stats(stats, self.invariant_variables, "invariant")
        self.input_mean = np.concatenate([input_mean, inv_mean], axis=0)
        self.input_std = np.concatenate([input_std, inv_std], axis=0)

        (self.output_mean, self.output_std) = _load_stats(
            stats, self.output_variables, "output"
        )
        
        # Load stats for conservation variables (from input stats)
        if self.conservation_variables:
            (self.conservation_mean, self.conservation_std) = _load_stats(
                stats, self.conservation_var_names, "input"
            )
        else:
            self.conservation_mean = None
            self.conservation_std = None

    def __getitem__(self, idx):
        """Return the data sample (output, input, metadata) at index idx.
        
        Returns
        -------
        tuple
            (y, x, metadata) where:
            - y: normalized output (high-res) [C, H_high, W_high]
            - x: normalized input (upsampled low-res + invariants) [C, H_high, W_high]
            - metadata: dict containing conservation information
        
        Notes
        -----
        For conservation variables (e.g., precipitation):
        - Raw data: pr in physical units (kg/m²/s or mm/day)
        - Stored as: normalized_logpr = (log(pr + 1e-5) - mean) / std
        - In metadata['lowres_conservation']: ORIGINAL low-res in normalized log-space
        - To get back to physical units: denormalize → exp → subtract offset → clip
        
        This ensures conservation constraints are enforced on the PHYSICAL variable,
        not on the transformed/normalized version.
        """
        x = self.upsample(self.input[idx].copy())

        # add invariants to input
        (i, j) = self.coords[idx]
        inv = self.invariants[:, :self.img_shape[0], :self.img_shape[1]]
        x = np.concatenate([x, inv], axis=0)

        y = self.output[idx]

        x = self.normalize_input(x)
        y = self.normalize_output(y)
        
        # Prepare conservation metadata (original low-res, NOT upsampled)
        if self.conservation_lowres is not None:
            # Get original low-res for conservation variables
            x_lowres_conservation = self.conservation_lowres[idx].copy()  # [C_cons, H_low, W_low]
            
            # Normalize using input stats
            x_lowres_conservation = self.normalize_conservation(x_lowres_conservation)
            
            # Create metadata dictionary
            metadata = {
                'has_conservation': True,'lat_hr': self.lat_hr,}
            for i in range(len(self.conservation_var_names)):
                metadata['lowres_conservation_'+self.conservation_var_names[i]] = x_lowres_conservation[i:i+1,...]
                metadata['conservation_'+self.conservation_var_names[i]+"_index"] = [self._get_conservation_indices()[i]]
        else:
            metadata = {'has_conservation': False}
        
        return (y, x, metadata)
    
    def _get_conservation_indices(self):
        """Get the channel indices of conservation variables in input/output tensors."""
        indices = []
        for var_name in self.conservation_var_names:
            if var_name in self.input_variables:
                idx = self.input_variables.index(var_name)
                indices.append(idx)
        return indices

    def __len__(self):
        return self.input.shape[0]

    def longitude(self) -> np.ndarray:
        """Get longitude values from the dataset."""
        return np.full(self.img_shape, np.nan)

    def latitude(self) -> np.ndarray:
        """Get latitude values from the dataset."""
        return np.full(self.img_shape, np.nan)

    def input_channels(self) -> List[ChannelMetadata]:
        """Metadata for the input channels. A list of ChannelMetadata, one for each channel"""
        inputs = [ChannelMetadata(name=v) for v in self.input_variables]
        invariants = [
            ChannelMetadata(name=v, auxiliary=True) for v in self.invariant_variables
        ]
        return inputs + invariants

    def output_channels(self) -> List[ChannelMetadata]:
        """Metadata for the output channels. A list of ChannelMetadata, one for each channel"""
        return [ChannelMetadata(name=v) for v in self.output_variables]

    def time(self) -> List:
        """Get time values from the dataset."""
        datetimes = (
            datetime.datetime.utcfromtimestamp(t.tolist() / 1e9) for t in self.times
        )
        return [convert_datetime_to_cftime(t) for t in datetimes]

    def image_shape(self) -> Tuple[int, int]:
        """Get the (height, width) of the data (same for input and output)."""
        return self.img_shape

    def normalize_input(self, x: np.ndarray) -> np.ndarray:
        """Convert input from physical units to normalized data."""
        return (x - self.input_mean) / self.input_std

    def denormalize_input(self, x: np.ndarray) -> np.ndarray:
        """Convert input from normalized data to physical units."""
        return x * self.input_std + self.input_mean
    
    def normalize_conservation(self, x: np.ndarray) -> np.ndarray:
        """Normalize conservation variables (low-res)."""
        return (x - self.conservation_mean) / self.conservation_std
    
    def denormalize_conservation(self, x: np.ndarray) -> np.ndarray:
        """Denormalize conservation variables (low-res)."""
        return x * self.conservation_std + self.conservation_mean

    def normalize_output(self, x: np.ndarray) -> np.ndarray:
        """Convert output from physical units to normalized data."""
        return (x - self.output_mean) / self.output_std

    def denormalize_output(self, x: np.ndarray) -> np.ndarray:
        """Convert output from normalized data to physical units."""
        return x * self.output_std + self.output_mean

    def upsample(self, x):
        """Extend x around edges with linear extrapolation."""
        y_shape = (
            x.shape[0],
            x.shape[1] * self.upsample_factor,
            x.shape[2] * self.upsample_factor,
        )
        y = np.empty(y_shape, dtype=np.float32)
        _zoom_extrapolate(x, y, self.upsample_factor)
        return y

def _load_dataset(data_path, group, variables=None, stack_axis=1):
    with xr.open_dataset(data_path, group=group) as ds:
        if variables is None:
            variables = list(ds.keys())
        data = np.stack([ds[v] for v in variables], axis=stack_axis)
    return (data, variables)


def _load_stats(stats, variables, group):
    mean = np.array([stats[group][v]["mean"] for v in variables])[:, None, None].astype(
        np.float32
    )
    std = np.array([stats[group][v]["std"] for v in variables])[:, None, None].astype(
        np.float32
    )
    return (mean, std)


@jit(nopython=True)
def _zoom_extrapolate(x, y, factor):
    """Bilinear zoom with extrapolation.
    Use a numba function here because numpy/scipy options are rather slow.
    """
    s = 1 / factor
    for k in prange(y.shape[0]):
        for iy in range(y.shape[1]):
            ix = (iy + 0.5) * s - 0.5
            ix0 = int(math.floor(ix))
            ix0 = max(0, min(ix0, x.shape[1] - 2))
            ix1 = ix0 + 1
            for jy in range(y.shape[2]):
                jx = (jy + 0.5) * s - 0.5
                jx0 = int(math.floor(jx))
                jx0 = max(0, min(jx0, x.shape[2] - 2))
                jx1 = jx0 + 1

                x00 = x[k, ix0, jx0]
                x01 = x[k, ix0, jx1]
                x10 = x[k, ix1, jx0]
                x11 = x[k, ix1, jx1]
                djx = jx - jx0
                x0 = x00 + djx * (x01 - x00)
                x1 = x10 + djx * (x11 - x10)
                y[k, iy, jy] = x0 + (ix - ix0) * (x1 - x0)
