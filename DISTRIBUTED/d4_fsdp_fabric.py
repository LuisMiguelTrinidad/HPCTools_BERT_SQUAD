import os
import time

import torch
from common_data import load_and_tokenize, parse_args, peak_tflops
from lightning.fabric import Fabric
from lightning.fabric.strategies import FSDPStrategy
from torch.distributed.fsdp import BackwardPrefetch, ShardingStrategy
from torch.profiler import (
	ProfilerActivity,
	profile,
	schedule,
	tensorboard_trace_handler,
)
from torch.utils.data import DataLoader
from transformers import BertForQuestionAnswering, BertTokenizerFast
from transformers.models.bert.modeling_bert import BertLayer

WARMUP_STEPS   = 10
MEASURED_STEPS = 100
PEAK_TFLOPS    = peak_tflops(bf16=True)

def log_results(fabric, args, TAG, LOG_DIR, world_size, dt, flops_per_step_per_gpu, losses):
	losses_tensor = fabric.all_reduce(torch.stack(losses).float(), reduce_op="mean")
	losses_list   = losses_tensor.tolist()

	local_peak_gb = torch.tensor(torch.cuda.max_memory_allocated(fabric.device) / 1e9, device=fabric.device)
	peak_gb       = fabric.all_reduce(local_peak_gb, reduce_op="max").item()

	if fabric.is_global_zero:
		samples_per_s_gpu   = MEASURED_STEPS * args.batch_size / dt
		samples_per_s_total = samples_per_s_gpu * world_size
		tflops_per_gpu      = flops_per_step_per_gpu * MEASURED_STEPS / dt / 1e12
		tflops_total        = tflops_per_gpu * world_size
		mfu                 = 100 * tflops_per_gpu / PEAK_TFLOPS

		for i in range(9, len(losses_list), 10):
			fabric.print(f"step={i + 1} loss={losses_list[i]:.4f}")

		fabric.print("=" * 65)
		fabric.print(f"[{TAG}] world_size (GPUs):       {world_size}")
		fabric.print(f"[{TAG}] total samples/s:         {samples_per_s_total:.2f}")
		fabric.print(f"[{TAG}] samples/s / GPU:         {samples_per_s_gpu:.2f}")
		fabric.print(f"[{TAG}] max peak GPU memory:     {peak_gb:.2f} GB")
		fabric.print(f"[{TAG}] achieved TFLOP/s (tot):  {tflops_total:.2f} ({tflops_per_gpu:.2f} / GPU)")
		fabric.print(f"[{TAG}] MFU (per GPU):           {mfu:.2f} % (pico {PEAK_TFLOPS} TFLOP/s)")
		fabric.print(f"[{TAG}] final loss (synced):     {losses_list[-1]:.4f}")
		fabric.print(f"[{TAG}] profiler trace:          {LOG_DIR}")
		fabric.print("=" * 65)

def calculate_flops_per_gpu(raw_model, batch_size, max_length):
	n_params = sum(p.numel() for n, p in raw_model.named_parameters() if "embeddings" not in n)
	L, d = raw_model.config.num_hidden_layers, raw_model.config.hidden_size

	dense_flops = 6 * n_params * batch_size * max_length
	attn_flops  = 12 * L * (max_length ** 2) * d * batch_size
	return dense_flops + attn_flops

def main():
	args = parse_args()

	sharding_mode = os.environ.get("FSDP_STRATEGY", "SHARD_GRAD_OP")
	strategy_map = {
		"SHARD_GRAD_OP": 	ShardingStrategy.SHARD_GRAD_OP,
		"FULL_SHARD":    	ShardingStrategy.FULL_SHARD,
	}
	sharding_strategy = strategy_map[sharding_mode]

	strategy = FSDPStrategy(
		auto_wrap_policy	= {BertLayer},
		sharding_strategy	= sharding_strategy,
		backward_prefetch	= BackwardPrefetch.BACKWARD_PRE,
		forward_prefetch	= True,
		limit_all_gathers	= True,
		use_orig_params		= True,
	)
	fabric = Fabric(accelerator="gpu", strategy=strategy, precision="bf16-mixed")
	fabric.launch()
	
	rank       = fabric.global_rank
	world_size = fabric.world_size

	MODEL_NAME = "bert-base-uncased"
	LR         = 3e-5 * world_size
	VERSION    = f"d4_fabric_fsdp_{sharding_mode.lower()}_ws{world_size}"
	TAG        = f"{VERSION}_nw{args.num_workers}_bs{args.batch_size}"
	LOG_DIR    = f"./log/{TAG}"
	MAX_LENGTH = 384

	raw_model = BertForQuestionAnswering.from_pretrained(MODEL_NAME)
	tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

	flops_per_step_per_gpu = calculate_flops_per_gpu(raw_model, args.batch_size, MAX_LENGTH)

	optimizer = torch.optim.AdamW(raw_model.parameters(), lr=LR, weight_decay=1e-2, fused=True)

	model, optimizer = fabric.setup(raw_model, optimizer)
	model = torch.compile(model)

	total_samples = (WARMUP_STEPS + MEASURED_STEPS) * args.batch_size * world_size
	train_ds      = load_and_tokenize(tokenizer, max_length=MAX_LENGTH, max_train_samples=total_samples)

	loader = DataLoader(
		train_ds,
		batch_size			= args.batch_size,
		shuffle					= True,
		num_workers			= args.num_workers,
		pin_memory			= True,
		drop_last				= True,
		prefetch_factor	= 4,
	)
	loader = fabric.setup_dataloaders(loader)

	model.train()
	if fabric.is_global_zero:
		os.makedirs(LOG_DIR, exist_ok=True)
	fabric.barrier()

	losses = []
	torch.cuda.reset_peak_memory_stats(fabric.device)
	torch.cuda.synchronize(fabric.device)
	fabric.barrier()

	with profile(
		activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
		schedule=schedule(wait=1, warmup=1, active=5, repeat=1),
		record_shapes=True,
		on_trace_ready=tensorboard_trace_handler(LOG_DIR, worker_name=f"{VERSION}_rank{rank}"),
	) as prof:
		for step, batch in enumerate(loader, 1):
			optimizer.zero_grad()
			outputs = model(**batch)
			loss = outputs.loss
			fabric.backward(loss)
			optimizer.step()

			losses.append(loss.detach())
			if step == WARMUP_STEPS:
				torch.cuda.synchronize()
				fabric.barrier()
				t_start = time.perf_counter()
			elif step == WARMUP_STEPS + MEASURED_STEPS:
				break
			prof.step()

	torch.cuda.synchronize()
	fabric.barrier()
	dt = time.perf_counter() - t_start

	log_results(fabric, args, TAG, LOG_DIR, world_size, dt, flops_per_step_per_gpu, losses)

if __name__ == "__main__":
	main()
