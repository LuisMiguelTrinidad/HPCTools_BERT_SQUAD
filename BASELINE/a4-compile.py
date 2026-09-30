import os
import time

import torch
from torch.profiler import (
	ProfilerActivity,
	profile,
	schedule,
	tensorboard_trace_handler,
)
from torch.utils.data import DataLoader
from transformers import BertForQuestionAnswering, BertTokenizerFast

from BASELINE.common_data import load_and_tokenize, parse_args, peak_tflops

WARMUP_STEPS   = 10
MEASURED_STEPS = 100
PEAK_TFLOPS    = peak_tflops(bf16=True)

def main():
	args = parse_args()

	MODEL_NAME = "bert-base-uncased"
	LR = 3e-5
	VERSION = "a4_compile"
	TAG = f"{VERSION}_nw{args.num_workers}_bs{args.batch_size}"
	LOG_DIR = f"./log/{TAG}"
	MAX_LENGTH = 384

	device = torch.device("cuda")
	model = BertForQuestionAnswering.from_pretrained(MODEL_NAME).to(device)
	model = torch.compile(model)

	tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
	train_ds = load_and_tokenize(tokenizer, max_length=MAX_LENGTH, max_train_samples=(WARMUP_STEPS + MEASURED_STEPS) * args.batch_size)

	# FLOPs de un paso (fwd+bwd): 6*N por token en las capas densas (sin embeddings)
	# + 12*L*S*d por token en la atencion. Se cuentan todos los tokens, tambien el padding.
	n_params = sum(p.numel() for n, p in model.named_parameters() if "embeddings" not in n)
	L, d = model.config.num_hidden_layers, model.config.hidden_size

	dense_flops = 6 * n_params * args.batch_size * MAX_LENGTH
	attn_flops = 12 * L * (MAX_LENGTH ** 2) * d * args.batch_size
	flops_per_step = dense_flops + attn_flops

	loader = DataLoader(
		train_ds,
		batch_size=args.batch_size,
		num_workers=args.num_workers,
		pin_memory=True,
		drop_last=True,
		prefetch_factor=4
	)

	optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2, fused=True)

	model.train()
	os.makedirs(LOG_DIR, exist_ok=True)

	losses = []
	torch.cuda.reset_peak_memory_stats()
	torch.cuda.synchronize()

	with profile(
		activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
		schedule=schedule(wait=1, warmup=1, active=5, repeat=1),
		record_shapes=True,
		on_trace_ready=tensorboard_trace_handler(LOG_DIR, worker_name=VERSION),
	) as prof:
		for step, batch in enumerate(loader, 1):
			batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

			optimizer.zero_grad()
			with torch.autocast("cuda", dtype=torch.bfloat16):
				outputs = model(**batch)
				loss = outputs.loss
			loss.backward()
			optimizer.step()

			losses.append(loss.detach())
			if step == WARMUP_STEPS:
				torch.cuda.synchronize()
				t_start = time.perf_counter()
			elif step == WARMUP_STEPS + MEASURED_STEPS:
				break
			prof.step()

	torch.cuda.synchronize()
	dt = time.perf_counter() - t_start

	samples_per_s = MEASURED_STEPS * args.batch_size / dt
	tflops = flops_per_step * MEASURED_STEPS / dt / 1e12
	mfu = 100 * tflops / PEAK_TFLOPS
	peak_gb = torch.cuda.max_memory_allocated() / 1e9
	losses = torch.stack(losses).float().tolist()

	for i in range(9, len(losses), 10):
		print(f"step={i + 1} loss={losses[i]:.4f}")

	print("=" * 60)
	print(f"[{TAG}] samples/s:          {samples_per_s:.2f}")
	print(f"[{TAG}] peak GPU memory:    {peak_gb:.2f} GB")
	print(f"[{TAG}] achieved TFLOP/s:   {tflops:.2f}")
	print(f"[{TAG}] MFU:                {mfu:.2f} % (pico {PEAK_TFLOPS} TFLOP/s)")
	print(f"[{TAG}] final loss:         {losses[-1]:.4f}")
	print(f"[{TAG}] profiler trace:     {LOG_DIR}")
	print("=" * 60)

if __name__ == "__main__":
	main()