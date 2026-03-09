# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import os, time, psutil, hydra, torch, sys, json
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from physicsnemo import Module
from physicsnemo.models.diffusion import SFMPrecondSR, SFMPrecondEmpty
from physicsnemo.distributed import DistributedManager
from physicsnemo.launch.logging import PythonLogger, RankZeroLoggingWrapper
from physicsnemo.metrics.diffusion import (
    SFMLoss,
    SFMEncoderLoss,
    PISFMLoss
)
from physicsnemo.launch.utils import load_checkpoint, save_checkpoint
from datasets.dataset import init_train_valid_datasets_from_config
from helpers.train_helpers import (
    set_seed,
    configure_cuda_for_consistent_precision,
    compute_num_accumulation_rounds,
    handle_and_clip_gradients,
    is_time_for_periodic_task,
)
from helpers.sfm_utils import get_encoder
from conflictfree.utils import get_gradient_vector, apply_gradient_vector
from conflictfree.grad_operator import ConFIGOperator, PCGradOperator
from typing import Literal
import json
from conflictfree import *
from conflictfree.utils import *
from conflictfree.length_model import *

class UniProjectionLength(LengthModel):
    """
    Rescale the length of the target vector based on the projection of the gradients on the target vector.
    """

    def __init__(self):
        super().__init__()
        

    def rescale_length(self, 
                       target_vector:torch.Tensor,
                       gradients:Optional[torch.Tensor]=None,
                       losses:Optional[Sequence]=None)->torch.Tensor:

        unit_target_vector = unit_vector(target_vector)
        length = self.get_length(
            target_vector=target_vector,
            unit_target_vector=unit_target_vector,
            gradients=gradients,
            losses=losses
        ) 

        return length * unit_target_vector


    def get_length(self, target_vector:Optional[torch.Tensor]=None,
                         unit_target_vector:Optional[torch.Tensor]=None,
                         gradients:Optional[torch.Tensor]=None,
                         losses:Optional[Sequence]=None)->torch.Tensor:
        

        if gradients is None:
            raise ValueError("The ProjectLength model requires gradients information.")
        if unit_target_vector is None:
            unit_target_vector = unit_vector(target_vector)
        return torch.sum(torch.stack([torch.dot(unit_vector(grad_i),unit_target_vector) for grad_i in gradients]))

# Train the CorrDiff model using the configurations in "conf/config_training.yaml"
@hydra.main(version_base="1.2", config_path="conf", config_name="config_training")
def main(cfg: DictConfig) -> None:
    # Initialize distributed environment for training
    DistributedManager.initialize()
    dist = DistributedManager()

    # Initialize loggers
    if dist.rank == 0:
        writer = SummaryWriter(log_dir="tensorboard")
    logger = PythonLogger("main")
    logger0 = RankZeroLoggingWrapper(logger, dist)

    # Resolve and parse configs
    OmegaConf.resolve(cfg)
    dataset_cfg = OmegaConf.to_container(cfg.dataset)
    if hasattr(cfg, "validation"):
        train_test_split = True
        validation_dataset_cfg = OmegaConf.to_container(cfg.validation)
    else:
        train_test_split = False
        validation_dataset_cfg = None

    fp_optimizations = cfg.training.perf.fp_optimizations
    fp16 = fp_optimizations == "fp16"
    enable_amp = fp_optimizations.startswith("amp")
    amp_dtype = torch.float16 if (fp_optimizations == "amp-fp16") else torch.bfloat16

    logger.info(f"Saving the outputs in {os.getcwd()}")
    checkpoint_dir = os.path.join(
        cfg.training.io.get("checkpoint_dir", "."), f"checkpoints_{cfg.model.name}"
    )
    if cfg.training.hp.batch_size_per_gpu == "auto":
        cfg.training.hp.batch_size_per_gpu = (
            cfg.training.hp.total_batch_size // dist.world_size
        )

    # Set seeds and configure CUDA
    set_seed(dist.rank)
    configure_cuda_for_consistent_precision()

    # Instantiate the dataset
    data_loader_kwargs = {
        "pin_memory": True,
        "num_workers": cfg.training.perf.dataloader_workers,
        "prefetch_factor": cfg.training.perf.dataloader_workers,
    }
    (
        dataset,
        dataset_iterator,
        validation_dataset,
        validation_dataset_iterator,
    ) = init_train_valid_datasets_from_config(
        dataset_cfg,
        data_loader_kwargs,
        batch_size=cfg.training.hp.batch_size_per_gpu,
        seed=0,
        validation_dataset_cfg=validation_dataset_cfg,
        train_test_split=train_test_split,
    )
    
    # Parse image configuration & update model args
    dataset_channels = len(dataset.input_channels())
    img_in_channels = dataset_channels
    img_shape = dataset.image_shape()
    img_out_channels = len(dataset.output_channels())

    # Validate model type
    if cfg.model.name not in ("sfm_encoder", "sfm", "sfm_two_stage", "pi_sfm"):
        raise ValueError(f"Invalid model: {cfg.model.name}")

    # Model configuration
    model_args = {
        "img_out_channels": img_out_channels,
        "img_resolution": list(img_shape),
        "use_fp16": fp16,
    }
    
    standard_model_cfgs = {
        # "sfm": {"gridtype": "sinusoidal", "N_grid_channels": 4},
        "sfm": {},
        "sfm_two_stage": {"gridtype": "sinusoidal", "N_grid_channels": 4},
        "sfm_encoder": {},
        # "pi_sfm": {"gridtype": "sinusoidal", "N_grid_channels": 4},
        "pi_sfm": {},
    }

    model_args.update(standard_model_cfgs[cfg.model.name])
    if hasattr(cfg.model, "model_args"):
        model_args.update(OmegaConf.to_container(cfg.model.model_args))
    # Instantiate denoiser network
    if cfg.model.name == "sfm_encoder":
        denoiser_net = SFMPrecondEmpty()
    else:
        denoiser_net = SFMPrecondSR(img_in_channels=img_in_channels, **model_args)

    denoiser_net.train().requires_grad_(True).to(dist.device)
    denoiser_ema = copy.deepcopy(denoiser_net).eval().requires_grad_(False)
    
    ema_halflife_nimg = int(cfg.training.hp.ema * 1000000)
    ema_rampup_ratio = float(cfg.training.hp.get("ema_rampup_ratio", 0.5))

    # Create or load encoder
    if cfg.model.name in ["sfm", "sfm_encoder", "pi_sfm"]:
        encoder_net = get_encoder(cfg)
        encoder_net.train().requires_grad_(True).to(dist.device)
        logger0.success("Constructed encoder network successfully")
    else:  # "sfm_two_stage"
        if not hasattr(cfg.training.io, "encoder_checkpoint_path"):
            raise KeyError("Need encoder_checkpoint_path for sfm_two_stage")
        encoder_checkpoint_path = to_absolute_path(cfg.training.io.encoder_checkpoint_path)
        if not os.path.exists(encoder_checkpoint_path):
            raise FileNotFoundError(f"Encoder checkpoint not found: {encoder_checkpoint_path}")
        encoder_net = Module.from_checkpoint(encoder_checkpoint_path)
        encoder_net.eval().requires_grad_(False).to(dist.device)
        logger0.success("Loaded pre-trained encoder network")

    # Instantiate loss function
    use_config = cfg.training.hp.get("use_config", False)  # Default: standard training
    
    if cfg.model.name in ("sfm", "sfm_two_stage"):
        if use_config:
            loss_fn = SFMLossConFIG(
                encoder_loss_type=cfg.model.encoder_loss_type,
                encoder_loss_weight=cfg.model.encoder_loss_weight,
                sigma_min=cfg.model.sigma_min,
            )
        else:
            loss_fn = SFMLoss(
                encoder_loss_type=cfg.model.encoder_loss_type,
                encoder_loss_weight=cfg.model.encoder_loss_weight,
                sigma_min=cfg.model.sigma_min,
            )
        if cfg.model.name == "sfm":
            loss_fn_encoder = SFMEncoderLoss(encoder_loss_type="l2")
            
    elif cfg.model.name == "sfm_encoder":
        loss_fn = SFMEncoderLoss(encoder_loss_type=cfg.model.encoder_loss_type)
        
    elif cfg.model.name == "pi_sfm":
        # Load statistics for physical losses
        with open(dataset_cfg.get("stats_path", "."), "r") as f:
            stats = json.load(f)

        # Precipitation
        if not cfg.model.get("use_log_precipitation", False):
            pr_mean_input = stats["input"]["pr"]["mean"]
            pr_std_input = stats["input"]["pr"]["std"]
            pr_mean_output = stats["output"]["pr"]["mean"]
            pr_std_output = stats["output"]["pr"]["std"]
        else:
            pr_mean_input = stats["input"]["logpr"]["mean"]
            pr_std_input = stats["input"]["logpr"]["std"]
            pr_mean_output = stats["output"]["logpr"]["mean"]
            pr_std_output = stats["output"]["logpr"]["std"]

        # Humidity
        hus_mean_input = stats["input"]["hus_sfc"]["mean"]
        hus_std_input = stats["input"]["hus_sfc"]["std"]
        hus_mean_output = stats["output"]["hus_sfc"]["mean"]
        hus_std_output = stats["output"]["hus_sfc"]["std"]

        # # Temperature (for supersaturation)
        # tas_mean_output = stats["output"]["tas"]["mean"]
        # tas_std_output = stats["output"]["tas"]["std"]

        # # Surface pressure (for supersaturation)
        # ps_mean_output = stats["output"]["pres_sfc"]["mean"]
        # ps_std_output = stats["output"]["pres_sfc"]["std"]
        # ps_units = cfg.model.get("ps_units", "Pa")

        upsample_factor = dataset.upsample_factor
        # Always use PISFMLoss (returns separate losses)
        # Works for both standard and ConFIG modes
        # loss_fn = PISFMLossCC(
        #             encoder_loss_type=cfg.model.encoder_loss_type,
        #             # Precipitation
        #             pr_mean_input=pr_mean_input,
        #             pr_std_input=pr_std_input,
        #             pr_mean_output=pr_mean_output,
        #             pr_std_output=pr_std_output,
        #             # Humidity
        #             hus_mean_input=hus_mean_input,
        #             hus_std_input=hus_std_input,
        #             hus_mean_output=hus_mean_output,
        #             hus_std_output=hus_std_output,
        #             # Temperature & Pressure (for supersaturation)
        #             tas_mean_output=tas_mean_output,
        #             tas_std_output=tas_std_output,
        #             ps_mean_output=ps_mean_output,
        #             ps_std_output=ps_std_output,
        #             ps_units=ps_units,
        #             # Model config
        #             upsample_factor=upsample_factor,
        #             use_log_precipitation=cfg.model.get("use_log_precipitation", False),
        #             sigma_min=cfg.model.sigma_min,
        #             conservation_loss_mode=cfg.model.get("conservation_loss_mode", "l2"),
        #             # Supersaturation
        #             supersaturation_margin=cfg.model.get("supersaturation_margin", 0.01),
        #             enable_supersaturation_loss=cfg.model.get("enable_supersaturation_loss", True),
        #         )
        loss_fn = PISFMLoss(
            encoder_loss_type=cfg.model.encoder_loss_type,
            pr_mean_input=pr_mean_input,
            pr_std_input=pr_std_input,
            pr_mean_output=pr_mean_output,
            pr_std_output=pr_std_output,
            hus_mean_input=hus_mean_input,
            hus_std_input=hus_std_input,
            hus_mean_output=hus_mean_output,
            hus_std_output=hus_std_output,
            upsample_factor=upsample_factor,
            # divergence_penalty=cfg.model.get("divergence_penalty", False),
            physics_downweight=cfg.model.get("physics_downweight", "False"),
            use_log_precipitation=cfg.model.get("use_log_precipitation", "False"),
            sigma_min=cfg.model.sigma_min,
            conservation_loss_mode=cfg.model.get("conservation_loss_mode", "l2"),
        )
        loss_fn_encoder = SFMEncoderLoss(encoder_loss_type="l2")
    else:
        raise NotImplementedError(f"Model {cfg.model.name} not supported.")

    logger0.info(f"Training mode: {'ConFIG gradient surgery' if use_config else 'Standard backpropagation'}")
    if cfg.model.name == "pi_sfm":
        logger0.info(f"Physical loss: ENABLED (weight={cfg.model.get('physical_loss_weight', 1.0)})")

    # Instantiate optimizer
    if cfg.model.name == "sfm_two_stage":
        params = denoiser_net.parameters()
    else:
        params = list(denoiser_net.parameters()) + list(encoder_net.parameters())

    optimizer = torch.optim.Adam(
        params=params, lr=cfg.training.hp.lr, betas=[0.9, 0.999], eps=1e-8
    )

    # Initialize gradient surgery operator (only if using ConFIG)
    if use_config:
        operator = ConFIGOperator()
        # operator = ConFIGOperator(length_model=UniProjectionLength()) # Modification of the grad normalization
        logger0.info("Using ConFIG operator for gradient surgery")

    # Enable distributed data parallel
    if dist.world_size > 1:
        ddp_denoiser_net = DistributedDataParallel(
            denoiser_net,
            device_ids=[dist.local_rank],
            broadcast_buffers=True,
            output_device=dist.device,
            find_unused_parameters=False,
        )
        if cfg.model.name != "sfm_two_stage":
            encoder_net = DistributedDataParallel(
                encoder_net,
                device_ids=[dist.local_rank],
                broadcast_buffers=True,
                output_device=dist.device,
                find_unused_parameters=False,
            )
    else:
        ddp_denoiser_net = denoiser_net

    start_time = time.time()

    # Compute gradient accumulation rounds
    batch_gpu_total, num_accumulation_rounds = compute_num_accumulation_rounds(
        cfg.training.hp.total_batch_size,
        cfg.training.hp.batch_size_per_gpu,
        dist.world_size,
    )
    batch_size_per_gpu = cfg.training.hp.batch_size_per_gpu
    logger0.info(f"Using {num_accumulation_rounds} gradient accumulation rounds")

    # Resume from checkpoint if exists
    if dist.world_size > 1:
        torch.distributed.barrier()
    try:
        cur_nimg = load_checkpoint(
            path=checkpoint_dir,
            models=[denoiser_net, encoder_net],
            optimizer=optimizer,
            device=dist.device,
        )
    except:
        cur_nimg = 0

    ############################################################################
    #                            MAIN TRAINING LOOP                            #
    ############################################################################
    
    def get_joint_gradient_vector(
        networks: list[torch.nn.Module], 
        none_grad_mode: Literal["raise", "zero", "skip"] = "skip"
    ) -> torch.Tensor:
        """Concatenate gradient vectors from multiple networks."""
        grads = []
        for net in networks:
            g = get_gradient_vector(net, none_grad_mode=none_grad_mode)
            if g is not None:
                grads.append(g)
        return torch.cat(grads, dim=0)

    def apply_joint_gradient_vector(
        networks: list[torch.nn.Module],
        grad_vec: torch.Tensor,
        none_grad_mode: Literal["zero", "skip"] = "skip",
        zero_grad_mode: Literal["skip", "pad_zero", "pad_value"] = "pad_value",
    ) -> None:
        """Split and apply gradient vector back to multiple networks."""
        start = 0
        for net in networks:
            length = sum(p.data.numel() for p in net.parameters())
            sub_vec = grad_vec[start:start+length]
            apply_gradient_vector(net, sub_vec, none_grad_mode=none_grad_mode, zero_grad_mode=zero_grad_mode)
            start += length

    logger0.info(f"Training for {cfg.training.hp.training_duration} images...")
    done = False

    # Running mean for loss monitoring
    average_loss_running_mean = 0
    n_average_loss_running_mean = 1
    
    # Physical loss warm-up period
    PHYSICAL_LOSS_WARMUP = cfg.training.hp.get("physical_loss_warmup", 0)
    physical_loss_enabled = (PHYSICAL_LOSS_WARMUP == 0)

    # MEMORY-OPTIMIZED TRAINING LOOP
    # Replace the main training loop section in train.py
    while not done:
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0
        grad_accumulator = None
        
        for round_idx in range(num_accumulation_rounds):
            img_clean, img_lr, metadata = next(dataset_iterator)
            img_clean = img_clean.to(dist.device).float()
            img_lr = img_lr.to(dist.device).float()

            if isinstance(metadata, dict) and 'lowres_conservation' in metadata:
                metadata['lowres_conservation'] = metadata['lowres_conservation'].to(dist.device)
            
            with torch.autocast("cuda", dtype=amp_dtype, enabled=enable_amp):
                # Compute losses based on model type
                if cfg.model.name == "pi_sfm":
                    # loss_fm, loss_enc, loss_phys_pr, loss_phys_hus = loss_fn(
                    #     denoiser_net=ddp_denoiser_net,
                    #     encoder_net=encoder_net,
                    #     img_clean=img_clean,
                    #     img_lr=img_lr,
                    #     metadata=metadata
                    # )
                    (loss_fm, loss_enc, loss_phys_pr, loss_phys_hus) = loss_fn(
                        denoiser_net=ddp_denoiser_net,
                        encoder_net=encoder_net,
                        img_clean=img_clean,
                        img_lr=img_lr,
                        metadata=metadata
                    )
                    loss_phys_pr = loss_phys_pr.sum() / batch_size_per_gpu
                    loss_phys_hus = loss_phys_hus.sum() / batch_size_per_gpu
                    loss_fm = loss_fm.sum() / batch_size_per_gpu
                    loss_enc = loss_enc.sum() / batch_size_per_gpu
                    loss_phys = loss_phys_hus + loss_phys_pr

                    if dist.rank == 0 and cur_nimg % (500 * batch_size_per_gpu) == 0:
                        # Print the three losses and the current image number (cur_img)
                        logger0.success(f"Physical loss = {loss_phys.item()}, "
                                        f"PR loss = {loss_phys_pr.item()}, "
                                        f"HUS loss = {loss_phys_hus.item()}, "
                                        f"SFM loss = {loss_fm.item()}, "
                                        f"Encoder loss = {loss_enc.item()}, "
                                        f"Current image number = {cur_nimg}, {batch_size_per_gpu}")
                    # Check physical loss warm-up
                    if cur_nimg >= PHYSICAL_LOSS_WARMUP and not physical_loss_enabled:
                        logger0.success(f"Physical loss ENABLED at step {cur_nimg}")
                        physical_loss_enabled = True
                    
                    # Combined SFM loss (FM + weighted encoder)
                    loss_sfm = loss_fm + cfg.model.encoder_loss_weight * loss_enc
                    
                    # Total loss including physical loss (if enabled)
                    if physical_loss_enabled:
                        total_loss = loss_sfm + cfg.model.physical_loss_weight * loss_phys
                    else:
                        total_loss = loss_sfm
                    
                    loss_accum += total_loss / num_accumulation_rounds
                    
                    loss_fm_log = loss_fm
                    loss_enc_log = loss_enc
                    loss_phys_log = loss_phys if physical_loss_enabled else None
                    
                else:
                    # Standard SFM model
                    if use_config:
                        loss_fm, loss_enc = loss_fn(
                            denoiser_net=ddp_denoiser_net,
                            encoder_net=encoder_net,
                            img_clean=img_clean,
                            img_lr=img_lr,
                        )
                        loss_fm = loss_fm.sum() / batch_size_per_gpu
                        loss_enc = loss_enc.sum() / batch_size_per_gpu
                        total_loss = loss_fm + cfg.model.encoder_loss_weight * loss_enc
                    else:
                        total_loss = loss_fn(
                            denoiser_net=ddp_denoiser_net,
                            encoder_net=encoder_net,
                            img_clean=img_clean,
                            img_lr=img_lr,
                        )
                        total_loss = total_loss.sum() / batch_size_per_gpu
                    
                    loss_accum += total_loss / num_accumulation_rounds

            del img_clean, img_lr
            if isinstance(metadata, dict):
                if 'lowres_conservation' in metadata:
                    del metadata['lowres_conservation']
            
            # ============== GRADIENT COMPUTATION ==============
            if use_config:
                if cfg.model.name == "pi_sfm":
                    optimizer.zero_grad(set_to_none=True)
                    loss_sfm.backward(retain_graph=physical_loss_enabled)
                    grads_sfm = get_joint_gradient_vector(
                        [ddp_denoiser_net, encoder_net], none_grad_mode="zero"
                    ).detach()
                    
                    del loss_sfm, loss_fm, loss_enc
                    
                    if physical_loss_enabled:
                        optimizer.zero_grad(set_to_none=True)
                        loss_phys.backward(retain_graph=False)
                        grads_phys = get_joint_gradient_vector(
                            [ddp_denoiser_net, encoder_net], none_grad_mode="zero"
                        ).detach()
                        del loss_phys, loss_phys_pr, loss_phys_hus
                    else:
                        grads_phys = None
                    
                    del total_loss
                    
                    optimizer.zero_grad(set_to_none=True)
                    
                    # ConFIG projection
                    grads_list = [g for g in (grads_sfm, grads_phys) if g is not None]
                    if len(grads_list) == 1:
                        # Only one loss active (during warmup), no conflict to resolve
                        joint_grad = grads_list[0]
                    else:
                        joint_grad = operator.calculate_gradient(grads=grads_list)
                    
                    del grads_list, grads_sfm
                    if grads_phys is not None:
                        del grads_phys
                else:
                    optimizer.zero_grad(set_to_none=True)
                    total_loss.backward(retain_graph=False)
                    joint_grad = get_joint_gradient_vector(
                        [ddp_denoiser_net, encoder_net], none_grad_mode="zero"
                    ).detach()
                    del total_loss
                
                # Accumulate projected gradient
                if grad_accumulator is None:
                    grad_accumulator = joint_grad
                else:
                    grad_accumulator.add_(joint_grad)
                    del joint_grad
                    
            else:
                # Standard mode
                total_loss.backward()
                del total_loss
            
            # CHANGE 35: Clear CUDA cache every few rounds to prevent fragmentation
            # if round_idx % max(1, num_accumulation_rounds // 2) == 0:
            #     torch.cuda.empty_cache()

        # ============== LOSS SYNCHRONIZATION ==============
        loss_sum = torch.tensor([loss_accum], device=dist.device)
        if dist.world_size > 1:
            torch.distributed.barrier()
            torch.distributed.all_reduce(loss_sum, op=torch.distributed.ReduceOp.SUM)
        average_loss = (loss_sum / dist.world_size).cpu().item()
        del loss_sum
        
        # ============== GRADIENT SYNCHRONIZATION ==============
        if use_config and grad_accumulator is not None:
            if dist.world_size > 1:
                torch.distributed.all_reduce(
                    grad_accumulator, op=torch.distributed.ReduceOp.SUM
                )
                grad_accumulator.div_(dist.world_size)
            grad_accumulator.div_(num_accumulation_rounds)

        # Update running mean
        average_loss_running_mean += (
            average_loss - average_loss_running_mean
        ) / n_average_loss_running_mean
        n_average_loss_running_mean += 1

        if dist.rank == 0:
            writer.add_scalar("training_loss", average_loss, cur_nimg)
            writer.add_scalar("training_loss_running_mean", average_loss_running_mean, cur_nimg)
            
            if cfg.model.name == "pi_sfm" and 'loss_fm_log' in locals():
                writer.add_scalar("loss_components/fm", loss_fm_log.item(), cur_nimg)
                writer.add_scalar("loss_components/encoder", loss_enc_log.item(), cur_nimg)
                if physical_loss_enabled and loss_phys_log is not None:
                    writer.add_scalar("loss_components/physical", loss_phys_log.item(), cur_nimg)
                del loss_fm_log, loss_enc_log
                if loss_phys_log is not None:
                    del loss_phys_log

        # Reset running mean at periodic intervals
        if is_time_for_periodic_task(
            cur_nimg, cfg.training.io.print_progress_freq, done,
            cfg.training.hp.total_batch_size, dist.rank, rank_0_only=True
        ):
            average_loss_running_mean = 0
            n_average_loss_running_mean = 1

        # ============== LEARNING RATE UPDATE ==============
        lr_rampup = cfg.training.hp.lr_rampup
        for g in optimizer.param_groups:
            if lr_rampup > 0:
                g["lr"] = cfg.training.hp.lr * min(cur_nimg / lr_rampup, 1)
            if cur_nimg >= lr_rampup:
                g["lr"] *= cfg.training.hp.lr_decay ** ((cur_nimg - lr_rampup) // 5e6)
            current_lr = g["lr"]
            if dist.rank == 0:
                writer.add_scalar("learning_rate", current_lr, cur_nimg)

        # ============== APPLY GRADIENTS ==============
        if use_config:
            apply_joint_gradient_vector(
                [denoiser_net, encoder_net],
                grad_accumulator,
                none_grad_mode="zero",
                zero_grad_mode="pad_value",
            )
            del grad_accumulator
            grad_accumulator = None
        # clear any nans from the denoiser
        with torch.no_grad():
            for param in denoiser_net.parameters():
                if param.grad is not None:
                    torch.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)
        
        handle_and_clip_gradients(
            denoiser_net, grad_clip_threshold=cfg.training.hp.grad_clip_threshold
        )
        handle_and_clip_gradients(
            encoder_net, grad_clip_threshold=cfg.training.hp.grad_clip_threshold
        )

        # Optimizer step
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # ============== UPDATE EMA ==============
        if ema_rampup_ratio is not None:
            ema_halflife_nimg = min(ema_halflife_nimg, cur_nimg * ema_rampup_ratio)
        ema_beta = 0.5 ** (cfg.training.hp.total_batch_size / max(ema_halflife_nimg, 1e-8))
        
        with torch.no_grad():
            for p_ema, p_net in zip(denoiser_ema.parameters(), denoiser_net.parameters()):
                p_ema.copy_(p_net.detach().lerp(p_ema, ema_beta))

        cur_nimg += cfg.training.hp.total_batch_size
        done = cur_nimg >= cfg.training.hp.training_duration

        # Clear CUDA cache before validation
        # torch.cuda.empty_cache()

        # ============== VALIDATION ==============
        if validation_dataset_iterator is not None:
            if is_time_for_periodic_task(
                cur_nimg, cfg.training.io.validation_freq, done,
                cfg.training.hp.total_batch_size, dist.rank
            ):
                valid_loss_accum = 0
                rmse_encoder_valid_accum_mean = 0
                
                with torch.no_grad():
                    for val_step in range(cfg.training.io.validation_steps):
                        img_clean_valid, img_lr_valid, metadata_valid = next(validation_dataset_iterator)
                        img_clean_valid = img_clean_valid.to(dist.device).float().contiguous()
                        img_lr_valid = img_lr_valid.to(dist.device).float().contiguous()
                        
                        if isinstance(metadata_valid, dict) and 'lowres_conservation' in metadata_valid:
                            metadata_valid['lowres_conservation'] = metadata_valid['lowres_conservation'].to(dist.device)
                        
                        if cfg.model.name == "pi_sfm":
                            loss_fm_valid, loss_enc_valid, loss_phys_pr_valid, loss_phys_hus_valid = loss_fn(
                                denoiser_net=ddp_denoiser_net,
                                encoder_net=encoder_net,
                                img_clean=img_clean_valid,
                                img_lr=img_lr_valid,
                                metadata=metadata_valid,
                            )
                            loss_phys_valid = loss_phys_pr_valid + loss_phys_hus_valid
                            # Compute scalar immediately and delete tensors
                            if physical_loss_enabled:
                                loss_valid_scalar = (loss_fm_valid + 
                                                   cfg.model.encoder_loss_weight * loss_enc_valid + 
                                                   cfg.model.physical_loss_weight * loss_phys_valid).sum()
                            else:
                                loss_valid_scalar = (loss_fm_valid + 
                                                   cfg.model.encoder_loss_weight * loss_enc_valid).sum()
                            
                            del loss_fm_valid, loss_enc_valid, loss_phys_valid
                            
                        elif use_config:
                            loss_fm_valid, loss_enc_valid = loss_fn(
                                denoiser_net=ddp_denoiser_net,
                                encoder_net=encoder_net,
                                img_clean=img_clean_valid,
                                img_lr=img_lr_valid,
                            )
                            loss_valid_scalar = (loss_fm_valid + loss_enc_valid).sum()
                            del loss_fm_valid, loss_enc_valid
                        else:
                            loss_valid = loss_fn(
                                denoiser_net=ddp_denoiser_net,
                                encoder_net=encoder_net,
                                img_clean=img_clean_valid,
                                img_lr=img_lr_valid,
                            )
                            loss_valid_scalar = loss_valid.sum()
                            del loss_valid
                        
                        loss_valid_item = (loss_valid_scalar / batch_size_per_gpu).cpu().item()
                        del loss_valid_scalar
                        valid_loss_accum += loss_valid_item / cfg.training.io.validation_steps

                        if cfg.model.name in ["sfm", "pi_sfm"]:
                            rmse_encoder_valid = loss_fn_encoder(
                                denoiser_net=ddp_denoiser_net,
                                encoder_net=encoder_net,
                                img_clean=img_clean_valid,
                                img_lr=img_lr_valid,
                            )
                            rmse_encoder_valid_accum_mean += (
                                rmse_encoder_valid.mean((0, 2, 3)) / cfg.training.io.validation_steps
                            )
                            del rmse_encoder_valid
                        
                        del img_clean_valid, img_lr_valid
                        if isinstance(metadata_valid, dict) and 'lowres_conservation' in metadata_valid:
                            del metadata_valid['lowres_conservation']
                

                valid_loss_sum = torch.tensor([valid_loss_accum], device=dist.device)
                if dist.world_size > 1:
                    torch.distributed.barrier()
                    torch.distributed.all_reduce(valid_loss_sum, op=torch.distributed.ReduceOp.SUM)
                
                average_valid_loss = (valid_loss_sum / dist.world_size).item()
                del valid_loss_sum
                
                if dist.rank == 0:
                    writer.add_scalar("validation_loss", average_valid_loss, cur_nimg)
                    logger0.info(f"samples {cur_nimg:<9.1f} average_validation_loss {average_valid_loss}")

                    if (cfg.model.name in ["sfm", "pi_sfm"] and 
                        cfg.model.model_args["sigma_max"]["learnable"]):
                        denoiser_net.update_sigma_max(rmse_encoder_valid_accum_mean)
                
                # Clear cache after validation
                # torch.cuda.empty_cache()

        # ============== LOGGING ==============
        if is_time_for_periodic_task(
            cur_nimg, cfg.training.io.print_progress_freq, done,
            cfg.training.hp.total_batch_size, dist.rank, rank_0_only=True
        ):
            tick_end_time = time.time()
            fields = [
                f"samples {cur_nimg:<9.1f}",
                f"training_loss {average_loss:<7.2f}",
                f"training_loss_running_mean {average_loss_running_mean:<7.2f}",
                f"learning_rate {current_lr:<7.8f}",
                f"total_sec {(tick_end_time - start_time):<7.1f}",
                f"sec_per_tick {(tick_end_time - tick_start_time):<7.1f}",
                f"sec_per_sample {((tick_end_time - tick_start_time) / (cur_nimg - tick_start_nimg)):<7.2f}",
                f"cpu_mem_gb {(psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}",
                f"peak_gpu_mem_gb {(torch.cuda.max_memory_allocated(dist.device) / 2**30):<6.2f}",
                f"peak_gpu_mem_reserved_gb {(torch.cuda.max_memory_reserved(dist.device) / 2**30):<6.2f}",
            ]
            logger0.info(" ".join(fields))
            torch.cuda.reset_peak_memory_stats()

        # ============== SAVE CHECKPOINTS ==============
        if dist.world_size > 1:
            torch.distributed.barrier()
        
        if is_time_for_periodic_task(
            cur_nimg, cfg.training.io.save_checkpoint_freq, done,
            cfg.training.hp.total_batch_size, dist.rank, rank_0_only=True
        ):
            if cfg.model.name in ["sfm", "sfm_two_stage", "pi_sfm"]:
                save_list = [denoiser_net, encoder_net]
            else:
                save_list = [encoder_net]
            save_checkpoint(
                path=checkpoint_dir,
                models=save_list,
                optimizer=optimizer,
                epoch=cur_nimg,
            )
        

    logger0.info("Training Completed.")


if __name__ == "__main__":
    main()