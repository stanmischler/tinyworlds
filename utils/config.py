from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import argparse
import os
from omegaconf import OmegaConf

from torch.distributed.fsdp import MixedPrecisionPolicy, CPUOffloadPolicy
import torch


class DeviceType(str, Enum):
	CUDA: str = 'cuda'
	CPU: str = 'cpu'

@dataclass
class FSDPMixedPrecisionConfig:
    param_dtype: str = "bfloat16"
    reduce_dtype: str = "float32"
    output_dtype: str = "float32"
    cast_forward_inputs: bool = True

    def _resolve_dtype(self, value: str | torch.dtype) -> torch.dtype:
        if isinstance(value, torch.dtype):
            return value
        try:
            return getattr(torch, value)
        except AttributeError as exc:
            raise ValueError(f"Unknown torch dtype '{value}'") from exc

    def to_policy(self) -> MixedPrecisionPolicy:
        return MixedPrecisionPolicy(
            param_dtype=self._resolve_dtype(self.param_dtype),
            reduce_dtype=self._resolve_dtype(self.reduce_dtype),
            output_dtype=self._resolve_dtype(self.output_dtype),
            cast_forward_inputs=self.cast_forward_inputs,
        )


@dataclass
class DistributedConfig:
	use_ddp: bool = False
	use_fsdp: bool = False
	reshard_after_forward: bool = False
	fsdp_mixed_precision: FSDPMixedPrecisionConfig | None = field(default_factory=FSDPMixedPrecisionConfig)
	offload_policy: CPUOffloadPolicy | None = None

	def __post_init__(self) -> None:
		if self.use_ddp and self.use_fsdp:
			raise ValueError("DistributedConfig cannot enable both DDP and FSDP; choose only one.")

	def get_mixed_precision_policy(self) -> MixedPrecisionPolicy | None:
		if self.fsdp_mixed_precision is None:
			return None
		if isinstance(self.fsdp_mixed_precision, MixedPrecisionPolicy):
			return self.fsdp_mixed_precision
		return self.fsdp_mixed_precision.to_policy()


def _validate_amp_fsdp(amp: bool, distributed: DistributedConfig) -> None:
	if amp and distributed.use_fsdp:
		raise ValueError(
			"Disable AMP when using FSDP; configure mixed precision via distributed.fsdp_mixed_precision instead."
		)


def _validate_distibuted_training(nproc_per_node: int, distributed: DistributedConfig) -> None:
	if nproc_per_node > 1 and not (distributed.use_ddp or distributed.use_fsdp):
		raise ValueError(
			"nproc_per_node > 1 requires enabling distributed.use_ddp or distributed.use_fsdp."
		)


def _validate_distributed_device(device: DeviceType, distributed: DistributedConfig) -> None:
	current_device = device if isinstance(device, DeviceType) else DeviceType(device)
	if (distributed.use_ddp or distributed.use_fsdp) and current_device is not DeviceType.CUDA:
		raise ValueError("Distributed training (DDP/FSDP) requires device=cuda.")


@dataclass
class VideoTokenizerConfig:
	# Training
	batch_size_per_gpu: int
	gradient_accumulation_steps: int
	n_updates: int # number of optimizer.step(), excluding grad_accum_step
	learning_rate: float
	log_interval: int
	dataset: str
	context_length: int
	frame_size: int
	# Model
	patch_size: int
	embed_dim: int
	num_heads: int
	hidden_dim: int
	num_blocks: int
	latent_dim: int
	num_bins: int
	amp: bool
	tf32: bool
	compile: bool
	# distributed
	distributed: DistributedConfig
	nproc_per_node: int
	standalone: bool
	# W&B
	use_wandb: bool
	wandb_project: str
	# resume from checkpoint
	checkpoint: Optional[str]
	# Optimizer
	optimizer: str = "adamw"
	muon_momentum: float = 0.95
	muon_backend_steps: int = 5
	# device
	device: DeviceType = DeviceType.CUDA
	# other params
	fps: Optional[int] = None
	preload_ratio: Optional[float] = None
	# dataloader throughput (None = defaults in datasets/data_utils.py: 2 workers, no pin_memory)
	num_workers: Optional[int] = None
	pin_memory: Optional[bool] = None
	# True: no temporal attention in encoder/decoder (per-frame tokenizer)
	per_frame: bool = False
	# STA-62 bottleneck: "fsq" (default, discrete codes), "tanh" (continuous, tanh-bounded, decoder trained on latents noised
	# with per-sample std ~ |N(0, latent_noise^2)| x latent RMS) or "kl" (continuous KL-VAE, weight kl_weight)
	bottleneck: str = "fsq"
	latent_noise: float = 0.8
	kl_weight: float = 1e-6
	# held-out curve during training (evaluation/test_curve.py): test windows reconstructed noise-free every
	# test_eval_interval steps, logged as test/* and train_fixed/loss; same switches as DynamicsConfig
	test_eval_h5: Optional[str] = None
	test_eval_interval: int = 1000
	test_eval_limit: Optional[int] = None
	
	def __post_init__(self) -> None:
		_validate_amp_fsdp(self.amp, self.distributed)
		_validate_distibuted_training(self.nproc_per_node, self.distributed)
		_validate_distributed_device(self.device, self.distributed)


@dataclass
class LatentActionsConfig:
	# Training
	batch_size_per_gpu: int
	gradient_accumulation_steps: int
	n_updates: int # number of optimizer.step(), excluding grad_accum_step
	learning_rate: float
	log_interval: int
	dataset: str
	context_length: int
	frame_size: int
	# Model
	n_actions: int
	patch_size: int
	embed_dim: int
	num_heads: int
	hidden_dim: int
	num_blocks: int
	amp: bool
	tf32: bool
	compile: bool
	# distributed
	distributed: DistributedConfig
	nproc_per_node: int
	standalone: bool
	# W&B
	use_wandb: bool
	wandb_project: str
	# resume from checkpoint
	checkpoint: Optional[str]
	# Optimizer
	optimizer: str = "adamw"
	muon_momentum: float = 0.95
	muon_backend_steps: int = 5
	# device
	device: DeviceType = DeviceType.CUDA
	# other params
	fps: Optional[int] = None
	preload_ratio: Optional[float] = None
	# dataloader throughput (None = defaults in datasets/data_utils.py: 2 workers, no pin_memory)
	num_workers: Optional[int] = None
	pin_memory: Optional[bool] = None
	# anti-collapse (defaults = original behaviour): fraction of past-frame patches the decoder sees (0 = frame 0 only,
	# 1 = all), decoder predicts a correction to the last visible frame, weight of the code-usage entropy loss
	# (replaces the variance penalty when > 0) and of its per-sample confidence term
	decoder_keep_rate: float = 0.0
	decoder_residual: bool = False
	entropy_loss_weight: float = 0.0
	entropy_sample_weight: float = 0.1
	# encoder pooling ('mean' | 'attention'), extra reconstruction weight on pixels that change between frames,
	# continuous (Gaussian) actions with the KL held at action_kl_capacity nats instead of FSQ codes
	encoder_pooling: str = "mean"
	recon_change_weight: float = 0.0
	continuous_actions: bool = False
	action_kl_capacity: float = 2.0794
	action_kl_weight: float = 1.0
	action_fixed_noise: bool = False
	# encoder reads only frame differences ('frames' | 'diff'); decoder also gets where the player is (models/latent_actions.py)
	encoder_input: str = "frames"
	decoder_hint: str = "none"   # 'none' | 'max_diff' | 'player'
	# action-conditioned global warp of frame t as the decoder's base ('none' | 'global' | 'global_only', CDNA-style)
	decoder_warp: str = "none"
	decoder_warp_radius: int = 12
	decoder_warp_entropy_weight: float = 0.0   # warp-kernel sharpness penalty (0 = off), ramped in over the next knob's steps
	decoder_warp_entropy_ramp: int = 3000
	# winner-takes-all warp training: decode under every code, Sinkhorn-balanced assignment, encoder predicts it (False = off)
	decoder_warp_wta: bool = False
	wta_sinkhorn_eps: float = 0.05
	wta_encoder_weight: float = 1.0
	# warp_local: window radius (px) moved by the flipped kernel where the camera is still (0 = off)
	decoder_warp_local: int = 0
	decoder_warp_local_mask: bool = False   # move only changed pixels inside the window
	wta_balance: float = 1.0   # Sinkhorn column-normalisation exponent (1 = equal partition)
	decoder_warp_local_gate: float = 0.0   # strict blurred-translation gate for the local mode (0 = off)
	decoder_warp_local_blur: int = 1   # blur (px) for the gate and the local WTA cost (1 = none)
	wta_kernel_repulsion: float = 0.0   # weight of the summed pairwise warp-kernel overlap (0 = off)
	# OT-conditioned LAM (STA-35): .npz of per-pair token transport plans aligned with the dataset .h5
	# (experiments/patch_similarity/patch_similarity.py ot-plans), fed to the encoder and/or the decoder
	ot_plans: Optional[str] = None
	ot_encoder: bool = False
	ot_decoder: str = "none"     # 'none' | 'where' | 'plan'
	# STA-35 itc_loop i5: auxiliary pseudo-label head on the encoder's action latent. aux_labels = .npz of
	# experiments/itc_actions/itc_pseudo.py (rows = .h5 frames, label of the pair (t, t + frame_skip), -1 = none), column aux_label_key;
	# CE weight aux_label_weight (0 = off, original)
	aux_labels: Optional[str] = None
	aux_label_key: str = "code_itc"
	aux_label_weight: float = 0.0
	aux_label_classes: int = 9
	# STA-35 itc_loop i6 (B2): where the aux CE acts. 'latent' = linear head on tanh(action latent) (i5, default);
	# 'codes' = soft code distribution code_probs [N, n_actions] @ softmax(learned [n_actions, classes] map), so the quantised
	# sign pattern itself must carry the class
	aux_label_target: str = "latent"
	
	def __post_init__(self) -> None:
		_validate_amp_fsdp(self.amp, self.distributed)
		_validate_distibuted_training(self.nproc_per_node, self.distributed)
		_validate_distributed_device(self.device, self.distributed)


@dataclass
class DynamicsConfig:
	# Training
	batch_size_per_gpu: int
	gradient_accumulation_steps: int
	n_updates: int # number of optimizer.step(), excluding grad_accum_step
	learning_rate: float
	log_interval: int
	dataset: str
	context_length: int
	frame_size: int
	# Model (must match tokenizer)
	patch_size: int
	embed_dim: int
	num_heads: int
	hidden_dim: int
	num_blocks: int
	latent_dim: int
	num_bins: int
	n_actions: int
	use_actions: bool
	# Paths
	video_tokenizer_path: Optional[str]
	latent_actions_path: Optional[str]
	# Perf
	amp: bool
	tf32: bool
	compile: bool
	# distributed
	distributed: DistributedConfig
	nproc_per_node: int
	standalone: bool
	# W&B
	use_wandb: bool
	wandb_project: str
	# resume from checkpoint
	checkpoint: Optional[str]
	# MoE
	use_moe: bool = False
	num_experts: int = 4
	top_k_experts: int = 2
	moe_aux_loss_coeff: float = 0.01
	# Masking: prob. that a batch uses clean context + fully masked last frame (0.0 = original MaskGIT-only masking)
	full_last_frame_mask_prob: float = 0.0
	# Action dropout: prob. that a sample's actions are replaced by a learned null action (0.0 = always LAM actions,
	# 1.0 = unconditioned model). Stage-yaml only: a value in training.yaml would override every arm of an ablation.
	# Flow dynamics: each action of the window is dropped independently (enables guidance, eval_next_frame --guidance-scale).
	action_dropout_prob: float = 0.0
	# Where the dynamics model's actions come from: "lam" = latent action model (Genie, action-less video),
	# "gt" = the dataset's ground-truth actions (Push-T); gt needs no LAM checkpoint and sets conditioning_dim from the data
	action_source: str = "lam"
	# Precomputed actions (STA-42, scripts/actions/como_actions.py): .npy [N, A] of raw actions per .h5 row (row i = transition
	# (i, i + frame_skip)), served by the dataset and passed through the LAM's standardize() (CoMoActions) instead of
	# running its encoder on every batch. None = encode on the fly (original behaviour). Needs action_source lam.
	action_file: Optional[str] = None
	# Dynamics training mask: "maskgit" (default, see full_last_frame_mask_prob) or "random_target" (models/dynamics.py)
	mask_mode: str = "maskgit"
	# Copy prior: learned logit bonus for keeping the previous frame's token at each patch (False = original model)
	copy_prior: bool = False
	# Seed for init, masking and batch order (None = unseeded, as before)
	seed: Optional[int] = None
	# Generator (STA-28): "maskgit" (default, models/dynamics.py) or "flow" (flow matching on the continuous FSQ latents
	# of the last frame, rounded to the grid at the end, models/flow_dynamics.py) or "edm" (EDM diffusion, same backbone)
	# or "regression" (one-pass MSE regression, same backbone).
	# The fm_* knobs below only apply to "flow"; qk_norm / ema apply to flow, biflow, edm and regression.
	dynamics_type: str = "maskgit"
	fm_pred: str = "v"        # network output: "v" velocity, "x" clean latents (velocity derived); loss: see fm_loss_space
	fm_shift: float = 1.0     # SD3 timestep shift toward noise, training and sampling (1.0 = uniform)
	qk_norm: bool = True      # RMSNorm on queries/keys (flow only)
	rope: bool = False        # flow only: 2D rotary positions in the spatial attention (models/positional_encoding.py rotary_table)
	fm_loss_space: str = "v"  # flow only: the loss compares velocities ("v", original) or clean frames ("x" = velocity error times s^2)
	ema_decay: float = 0.0    # EMA of the weights, saved as ema_state_dict.pt and used for sampling (0 = off)
	# Copy-last flow (STA-61). dynamics_type "flow" + fm_source "copy" = FlowC2S: the flow starts from the previous frame's
	# latents + fm_source_noise * N(0, I) instead of N(0, I). dynamics_type "biflow" = Video Bi-flow (two nets, velocity +
	# denoiser): training noise alpha ~ U(0, bf_alpha_max), sampling starts at prev + bf_eps * N(0, I).
	fm_source: str = "noise"
	fm_source_noise: float = 0.0
	# Brownian bridge (fm_source "bridge", ViBT arXiv 2511.23199): starts from the clean previous frame, path noise
	# fm_source_noise * sqrt(t (1 - t)), t ~ U(0, bridge_t_max), stochastic sampler; fm_shift only shapes the sampling grid.
	# bridge_loss "stabilised" divides the velocity MSE by alpha^2 (bridge_delta guards static frame pairs), "plain" does not.
	bridge_loss: str = "stabilised"
	bridge_t_max: float = 0.999
	bridge_delta: float = 1e-4
	# Variable context (flow only): each training batch keeps its first Tc + 1 frames, Tc ~ U{1, ..., T - 1}, so
	# the model also learns to predict from short histories (NanoWM's 1 context frame -> 3 rollout). False = always T - 1.
	fm_random_context: bool = False
	# Context noise (flow, fm_source "noise"): each training context frame is mixed with noise at a level
	# s ~ U(0, context_noise_max), flagged in its flow time input, so rollouts of the model's own frames stay stable. 0 = off.
	context_noise_max: float = 0.0
	# Correction training (Ahn et al. 2026, arXiv 2610.14136, flow only, models/flow_dynamics.py): a corrector network (a copy of the
	# dynamics net when fine-tuning from init_weights) refines the predicted clean frame; loss = flow loss +
	# correction_weight * corrected-velocity loss. Corrections per sampling step are an eval knob (--correction-k).
	correction: bool = False
	correction_weight: float = 1.0
	bf_alpha_max: float = 1.0
	bf_eps: float = 0.1
	# Fine-tune init (STA-61): a dynamics checkpoint dir whose weights (EMA if present) initialise the model and its EMA;
	# optimizer, scheduler and step start fresh (unlike `checkpoint`, which resumes)
	init_weights: Optional[str] = None
	# with init_weights, continue a run instead: True = the model starts from the checkpoint's trained weights
	# (model_state_dict.pt) and its EMA from the checkpoint's EMA weights; False = both start from the EMA weights (before)
	init_online_weights: bool = False
	# Learning rate schedule: None = linear warm-up over 5% of n_updates, then cosine down to 1% of learning_rate (before);
	# N = linear warm-up over N steps, then learning_rate constant
	constant_lr_warmup_steps: Optional[int] = None
	# Own outputs as context (flow, fm_source "noise", actions from the loader: action_file or gt): the loader yields clips
	# of 2 * context_length - 1 frames; the trained window is the last context_length frames, and its context frames are
	# first remade by the model being trained, one after the other, each from the frames before it, without gradient
	# (FlowDynamicsModel.remake_context). The loss is the usual one, on the real last frame. False = real context (before)
	context_remake: bool = False
	# held-out curve during training (evaluation/test_curve.py, flow dynamics with an action model): test windows scored
	# every test_eval_interval steps with the EMA weights, logged as test/*; for watching only. test_eval_h5 None = the
	# dataset's test file (datasets/data_utils.py TEST_H5, *_TRAIN datasets only); test_eval_interval 0 = off;
	# test_eval_limit = first N windows only (smoke tests; None = all)
	test_eval_h5: Optional[str] = None
	test_eval_interval: int = 1000
	test_eval_limit: Optional[int] = None
	# Focal log-frequency loss (Degeorge et al. 2026, "Balancing Frequencies and Pixels in Flow Matching", flow only,
	# models/frequency_loss.py): the predicted clean latent x1_hat is decoded by the frozen tokenizer and compared with
	# the decoded target in the 2D Fourier domain. fm_loss "v" = velocity MSE only (original); "f" = f-loss only;
	# "fv" = lambda * f_loss_scale * f-loss + (1 - lambda) * v-loss, lambda = sigmoid(-(step - f_switch_step) / f_switch_width)
	fm_loss: str = "v"
	f_loss_scale: float = 1.0
	f_switch_step: int = 50000
	f_switch_width: int = 5000
	# Per-token velocity loss (flow only, models/flow_dynamics.py token_weighted_loss), e = per-token velocity error:
	# "mse" = mean(e) (original); "motion" = mean(e) + token_loss_weight * mean of e over the moving tokens (camera-
	# compensated pixel change, evaluation/motion.py moving_token_mask); "topk" = mean(e) + token_loss_weight * mean of each
	# sample's worst topk_frac tokens; "focal" = mean(sg((e / per-sample mean e)^focal_gamma) * e)
	token_loss: str = "mse"
	token_loss_weight: float = 1.0
	topk_frac: float = 0.05
	focal_gamma: float = 1.0
	# token_loss "motion" only: True = the moving-token term is each sample's mean error over its moving tokens, averaged
	# over the samples that have motion; False = pooled over the batch's moving tokens (original)
	motion_loss_per_sample: bool = False
	# Regularisation against memorising the training video (flow only; all off by default = original recipe):
	# token_shift = max random shift in tokens (1 token = patch_size px) of the whole clip on the latent grid, per sample,
	# zero fill, the revealed border left out of the loss (datasets/token_shift.py); 0 = off.
	# dropout = on every attention / feed-forward output of the backbone. weight_decay = AdamW/Muon decay of the weight
	# matrices (0.01 was hard-coded before).
	token_shift: int = 0
	dropout: float = 0.0
	weight_decay: float = 0.01
	# token_loss "focal" only: leave out of the loss the tokens of the strip revealed by the camera scroll (new content,
	# unpredictable from the context, so they would get the largest weights)
	focal_exclude_scroll_strip: bool = False
	# token_loss "focal" only, instead of leaving the strip out: keep it in the loss with its error weight capped at 1, the
	# mean error of the weights taken over the tokens outside it. The strip is learned like an ordinary token without taking the loss
	focal_strip_clip: bool = False
	# Action token (flow only): each frame's action also enters as one extra token appended to the frame's tokens
	# (zero-init Linear(A -> embed_dim)), through every block, dropped before the output head; FiLM is kept.
	# False = FiLM only (original)
	action_token: bool = False
	# Sampled-frame loss (flow only, models/sampled_frame_loss.py): on up to sampled_loss_batch windows of the batch that
	# have a motion box (evaluation/motion.py motion_box, from the real last context frame and target), the next latent
	# is sampled from noise with sampled_loss_steps Euler steps, the gradient kept through the last sampled_loss_grad_steps
	# only (DRaFT-K); it is decoded with the real context and the 32x32 box is compared with the real frame's:
	# loss += sampled_loss_weight * (LPIPS-alex + L1). 0 = off (original). The gradient reaches the kept velocities scaled by
	# their step size (endpoint, last of 32 steps with fm_shift 3: dt ~ 0.09; clean_guess: s_k, up to 1, so λ is calibrated per target); gradient clipping (norm 1) acts on the summed loss
	sampled_loss_weight: float = 0.0
	sampled_loss_steps: int = 32
	sampled_loss_grad_steps: int = 1
	sampled_loss_batch: int = 16
	# what loss 2 scores: 'endpoint' = the decoded end of the sampler (gradient through its last sampled_loss_grad_steps
	# steps); 'clean_guess' = the one-shot clean-frame guess x_k + s_k * v at a random step k of the sampler
	# (FlowDynamicsModel.clean_guess_with_grad; sampled_loss_grad_steps unused)
	sampled_loss_target: str = 'endpoint'
	# stop training at this step but keep the lr schedule of n_updates (the f-loss-only run stops after the curves cross)
	stop_step: Optional[int] = None
	# set by train_dynamics.py from the tokenizer (STA-62): True = continuous latents, flow samples are not rounded to the grid
	continuous_latents: bool = False
	# Pixel space: no tokenizer; frames are cut into patch_size x patch_size patches of 3 p^2 pixel values (models/pixel_patches.py)
	# and the flow / EDM model predicts those directly (latent_dim is set to 3 p^2, video_tokenizer_path is unused)
	pixel_space: bool = False
	# EDM diffusion (dynamics_type "edm", models/flow_dynamics.py EDMDynamicsModel; defaults = DIAMOND): training noise
	# log sigma ~ N(edm_p_mean, edm_p_std^2), preconditioning sigma_data, sampling grid sigma_max -> sigma_min with rho
	edm_p_mean: float = -0.4
	edm_p_std: float = 1.2
	edm_sigma_data: float = 0.5
	edm_sigma_min: float = 0.002
	edm_sigma_max: float = 5.0
	edm_rho: float = 7.0
	# One-pass regression (dynamics_type "regression", models/flow_dynamics.py RegressionDynamicsModel): MSE on the next
	# latents, the new frame's slot = zeros (direct) or the last context frame with the output added to it (residual)
	regression_residual: bool = False
	# Optimizer
	optimizer: str = "adamw"
	muon_momentum: float = 0.95
	muon_backend_steps: int = 5
	# device
	device: DeviceType = DeviceType.CUDA
	# other params
	fps: Optional[int] = None
	preload_ratio: Optional[float] = None
	# multi-file datasets (datasets.data_utils.MULTI_VIDEO): rows between a window's frames on the extra 15 fps files
	# (YouTube); 1 = every stored frame (old behaviour), 2 = the same scroll per step as the base file's skip 4. action_file
	# rows must hold the pairs (r, r + this) there (experiments/small_action/dynamics_actions.py --extra-skip)
	extra_frame_skip: int = 1
	# dataloader throughput (None = defaults in datasets/data_utils.py: 2 workers, no pin_memory)
	num_workers: Optional[int] = None
	pin_memory: Optional[bool] = None
	
	def __post_init__(self) -> None:
		_validate_amp_fsdp(self.amp, self.distributed)
		_validate_distibuted_training(self.nproc_per_node, self.distributed)
		_validate_distributed_device(self.device, self.distributed)


@dataclass
class TrainingConfig:
	# WandB
	use_wandb: bool
	wandb_project: str
	# Dataset
	dataset: str
	# Config paths for stages
	video_tokenizer_config: str
	latent_actions_config: str
	dynamics_config: str
	# Which stages to run
	run_video_tokenizer: bool
	run_latent_actions: bool
	run_dynamics: bool
	# Shared model params
	patch_size: int
	context_length: int
	frame_size: int
	latent_dim: int
	num_bins: int
	n_actions: int
	# Performance
	amp: bool
	tf32: bool
	compile: bool
	# distributed
	distributed: DistributedConfig
	nproc_per_node: int
	standalone: bool
	# device
	device: DeviceType = DeviceType.CUDA
	# These can vary per model
	embed_dim: Optional[int] = None
	num_heads: Optional[int] = None
	hidden_dim: Optional[int] = None
	num_blocks: Optional[int] = None
	learning_rate: Optional[float] = None
	batch_size_per_gpu: Optional[int] = None
	gradient_accumulation_steps: Optional[int] = None
	log_interval: Optional[int] = None
	n_updates: Optional[int] = None # number of optimizer.step(), excluding grad_accum_step
	fps: Optional[int] = None
	preload_ratio: Optional[float] = None
	# dataloader throughput (None = defaults in datasets/data_utils.py: 2 workers, no pin_memory)
	num_workers: Optional[int] = None
	pin_memory: Optional[bool] = None
	# MoE (dynamics only)
	use_moe: bool = False
	num_experts: int = 4
	top_k_experts: int = 2
	moe_aux_loss_coeff: float = 0.01
	# Optimizer
	optimizer: str = "adamw"
	muon_momentum: float = 0.95
	muon_backend_steps: int = 5
	
	def __post_init__(self) -> None:
		_validate_amp_fsdp(self.amp, self.distributed)
		_validate_distibuted_training(self.nproc_per_node, self.distributed)
		_validate_distributed_device(self.device, self.distributed)


@dataclass
class InferenceConfig:
	video_tokenizer_path: Optional[str]
	latent_actions_path: Optional[str]
	dynamics_path: Optional[str]
	device: str
	generation_steps: int
	context_window: int
	fps: int
	temperature: float
	use_actions: bool
	teacher_forced: bool
	use_latest_checkpoints: bool
	prediction_horizon: int
	dataset: str
	use_gt_actions: bool
	# Inference performance options
	amp: bool
	tf32: bool
	compile: bool
	# Interactive mode (user enters action ids)
	use_interactive_mode: bool
	preload_ratio: Optional[float] = None


def load_config(config_cls, default_config_path: Optional[str] = None):
	parser = argparse.ArgumentParser(add_help=True)
	parser.add_argument("--config", type=str, default=default_config_path)
	# Accept dotlist overrides like key=value
	parser.add_argument("overrides", nargs=argparse.REMAINDER)
	args = parser.parse_args()

	# Build a structured schema from the dataclass TYPE, not an instance.
	# This allows Python-side defaults to be omitted and provided solely via YAML.
	base = OmegaConf.structured(config_cls)
	cfg = base

	if args.config is not None:
		if not os.path.isfile(args.config):
			raise FileNotFoundError(f"Config file not found: {args.config} (cwd: {os.getcwd()})")
		file_cfg = OmegaConf.load(args.config)
		cfg = OmegaConf.merge(cfg, file_cfg)

	# Merge dotlist overrides if any (ignore leading '--')
	dot_overrides = [s.lstrip('-') for s in (args.overrides or []) if '=' in s]
	if dot_overrides:
		cli_cfg = OmegaConf.from_dotlist(dot_overrides)
		cfg = OmegaConf.merge(cfg, cli_cfg)

	# Return a typed dataclass instance
	return OmegaConf.to_object(cfg)


def load_stage_config_merged(config_cls, default_config_path: Optional[str] = None, training_config_path: Optional[str] = None):
	"""Load a stage config YAML, then overlay values from training_config.yaml (priority),
	restricted to keys that exist in the stage schema. CLI dotlist overrides still have highest priority.
	"""
	parser = argparse.ArgumentParser(add_help=True)
	parser.add_argument("--config", type=str, default=default_config_path)
	parser.add_argument("--training_config", type=str, default=training_config_path or os.path.join(os.getcwd(), 'configs', 'training.yaml'))
	parser.add_argument("overrides", nargs=argparse.REMAINDER)
	args = parser.parse_args()

	# Build a structured schema from the dataclass TYPE, not an instance.
	base = OmegaConf.structured(config_cls)
	cfg = base

	# Load stage file
	if args.config is not None:
		if not os.path.isfile(args.config):
			raise FileNotFoundError(f"Config file not found: {args.config} (cwd: {os.getcwd()})")
		stage_file_cfg = OmegaConf.load(args.config)
		cfg = OmegaConf.merge(cfg, stage_file_cfg)

	# Load training config and filter to known keys
	if args.training_config and os.path.isfile(args.training_config):
		training_file_cfg = OmegaConf.load(args.training_config)
		# Convert to plain dict to filter
		training_container = OmegaConf.to_container(training_file_cfg, resolve=True) or {}
		allowed_keys = set(cfg.keys())
		filtered_training = {k: v for k, v in training_container.items() if k in allowed_keys and v is not None}
		if filtered_training:
			training_cfg_filtered = OmegaConf.create(filtered_training)
			# Training config takes priority over stage
			cfg = OmegaConf.merge(cfg, training_cfg_filtered)

	# Merge CLI overrides if any (ignore leading '--')
	dot_overrides = [s.lstrip('-') for s in (args.overrides or []) if '=' in s]
	if dot_overrides:
		cli_cfg = OmegaConf.from_dotlist(dot_overrides)
		cfg = OmegaConf.merge(cfg, cli_cfg)

	# Return a typed dataclass instance
	return OmegaConf.to_object(cfg) 
