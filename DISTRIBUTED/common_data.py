import argparse

import torch
from datasets import load_dataset

PEAKS = {
	"A100": (19.5, 312.0),
	"3070": (21.73, 43.45),
}

def parse_args():
	p = argparse.ArgumentParser()
	p.add_argument("--num_workers", type=int, default=0)
	p.add_argument("--batch_size", type=int, default=16)
	return p.parse_args()

def peak_tflops(bf16):
	name = torch.cuda.get_device_name()
	fp32, bf16_peak = next(v for k, v in PEAKS.items() if k in name)
	return bf16_peak if bf16 else fp32

def load_and_tokenize(tokenizer, max_length=384, doc_stride=128, max_train_samples=None):
	raw = load_dataset("rajpurkar/squad", split="train")
	if max_train_samples:
		raw = raw.select(range(max_train_samples))

	def prepare(ex):
		tok = tokenizer(
			ex["question"], ex["context"],
			truncation="only_second", max_length=max_length, stride=doc_stride,
			return_overflowing_tokens=True, return_offsets_mapping=True,
			padding="max_length",
		)
		sample_map = tok.pop("overflow_to_sample_mapping")
		offsets = tok.pop("offset_mapping")
		starts, ends = [], []
		for i, off in enumerate(offsets):
			ids = tok["input_ids"][i]
			cls = ids.index(tokenizer.cls_token_id)
			seq = tok.sequence_ids(i)
			ans = ex["answers"][sample_map[i]]
			s_char = ans["answer_start"][0]
			e_char = s_char + len(ans["text"][0])
			ts = 0
			while seq[ts] != 1:
				ts += 1
			te = len(ids) - 1
			while seq[te] != 1:
				te -= 1
			if not (off[ts][0] <= s_char and off[te][1] >= e_char):
				starts.append(cls)
				ends.append(cls)
			else:
				while ts < len(off) and off[ts][0] <= s_char:
					ts += 1
				starts.append(ts - 1)
				while off[te][1] >= e_char:
					te -= 1
				ends.append(te + 1)
		tok["start_positions"] = starts
		tok["end_positions"] = ends
		return tok

	ds = raw.map(prepare, batched=True, remove_columns=raw.column_names)
	if max_train_samples:
		ds = ds.select(range(max_train_samples))
	ds.set_format("torch")
	return ds
