"""Lee results/<GPU>/*.log y genera results/<GPU>/summary.md y results/RESULTS.md (tablas para el README)."""
import glob
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
FIELDS = {"samples/s": 0, "peak GPU memory": 1, "achieved TFLOP/s": 2, "MFU": 3, "final loss": 4}
PAT = re.compile(r"\] (samples/s|peak GPU memory|achieved TFLOP/s|MFU|final loss):\s+([\d.]+)")

out_all = []
for gpu_dir in sorted(glob.glob(f"{ROOT}/results/*/")):
	gpu = os.path.basename(gpu_dir.rstrip("/"))
	rows = []
	for f in glob.glob(f"{gpu_dir}/a*.log"):
		m = re.match(r"(a\d)(.*)_nw(\d+)_bs(\d+)\.log", os.path.basename(f))
		stage, name, nw, bs = m.group(1), m.group(2).strip("_-"), int(m.group(3)), int(m.group(4))
		vals = [None] * 5
		for k, v in PAT.findall(open(f).read()):
			vals[FIELDS[k]] = float(v)
		rows.append((stage, bs, name, nw, vals))
	rows.sort()
	base = next(r[4][0] for r in rows if r[0] == "a0")
	lines = [f"### {gpu}", "",
	         "| Etapa | num_workers | batch | samples/s | speedup | mem pico (GB) | TFLOP/s | MFU (%) | final loss |",
	         "|-------|-------------|-------|-----------|---------|---------------|---------|---------|------------|"]
	for stage, bs, name, nw, v in rows:
		if v[0] is None:
			lines.append(f"| {stage} {name} | {nw} | {bs} | OOM / fallo | - | - | - | - | - |")
		else:
			lines.append(f"| {stage} {name} | {nw} | {bs} | {v[0]:.2f} | {v[0] / base:.2f}x | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f} | {v[4]:.4f} |")
	table = "\n".join(lines) + "\n"
	open(f"{gpu_dir}/summary.md", "w").write(table)
	out_all.append(table)

open(f"{ROOT}/results/RESULTS.md", "w").write("\n".join(out_all))
print("\n".join(out_all))
