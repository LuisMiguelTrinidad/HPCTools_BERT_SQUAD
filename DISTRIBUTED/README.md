# DISTRIBUTED - BERT-base + SQuAD -- Multi-GPU

Lab AI - HPC Tools, Deliverable 2.

Part 2 of the deliverable. Fine-tuning of `bert-base-uncased` over SQuAD scaled to **2x NVIDIA A100 PCIe 40 GB GPUs**. Unlike `BASELINE`, **RTX 3070 results are not included** because a 2x RTX 3070 multi-GPU system was not available for these measurements.

Starting from the best single-GPU configuration (`a4-compile`), this deliverable compares three distributed data-parallel strategies in **native PyTorch** and **Lightning Fabric**. 

Since `bert-base-uncased` ($P \approx 109\text{ M}$ parameters) fits comfortably inside a single 40 GB GPU, sharding strategies like FSDP are not strictly required here and are implemented as a theoretical and practical exercise.

## Content

| Training files | Description |
|----------------|-------------|
| `d1_ddp_native.py` | `Run #1` - Native PyTorch `DistributedDataParallel` (DDP) |
| `d2_fsdp_native.py` | `Run #2 & #3` - Native PyTorch `FullyShardedDataParallel` (FSDP): `SHARD_GRAD_OP` (ZeRO-2) and `FULL_SHARD` (ZeRO-3) |
| `d3_ddp_fabric.py` | `Run #4` - Lightning Fabric with `DDPStrategy` (DDP) |
| `d4_fsdp_fabric.py` | `Run #5 & #6` - Lightning Fabric with `FSDPStrategy` (FSDP): `SHARD_GRAD_OP` (ZeRO-2) and `FULL_SHARD` (ZeRO-3) |

| Auxiliary files | Description |
|-----------------|-------------|
| `common_data.py` | `parse_args`, tokenization and theoretical peak performance of the GPUs |
| `launcher_1.sh` | SLURM job (`2x A100`) for the native `torchrun` experiments (`d1` and `d2`) |
| `launcher_2.sh` | SLURM job (`2x A100`) for the Lightning Fabric experiments (`d3` and `d4`) |
| `summarize.py` | Converts logs into markdown summary tables |

## Distributed Strategies Implemented

All three options split the dataset across GPUs (`DistributedSampler`) and scale the learning rate linearly ($\text{LR} = 3\cdot 10^{-5} \times \text{GPUs}$). 

To put the memory and communication costs of `bert-base-uncased` ($P \approx 109.5\text{ M}$ parameters, $L = 12$ layers, $S = 384$, $d = 768$) into practical terms:

- **Parameters & Gradients ($1P$)**: One full set of model weights or gradients in `BF16` ($2\text{ B/param}$) occupies **$1P = 109.5\text{ M} \times 2\text{ B} \approx \mathbf{219\text{ MB}}$** ($\mathbf{438\text{ MB}}$ in `FP32`). In mixed-precision training with AdamW — storing `BF16` weights ($2\text{ B}$), `BF16` gradients ($2\text{ B}$), `FP32` master weights ($4\text{ B}$), and `FP32` AdamW moments $m, v$ ($8\text{ B}$) — static model states require **$16\text{ B/param} \approx \mathbf{1.75\text{ GB}}$** (up to **$\sim 2.2\text{ GB}$** in DDP including communication buckets).
- **Activations per batch**: A single `BF16` tensor of shape $(S \times d)$ takes $384 \times 768 \times 2\text{ B} = \mathbf{0.59\text{ MB/sample}}$ ($\mathbf{7.1\text{ MB/sample}}$ across 12 layers). Because each layer saves multiple intermediate tensors for backward ($Q, K, V$, $S \times S$ attention maps, and $4d$ FFN tensors), deriving the total from `a4-compile` (`19.33 GB` at `bs=128` minus $1.75\text{ GB}$ of model states) gives **$\sim 137\text{ MB/sample}$**, or **$\mathbf{\sim 17.58\text{ GB}}$ of activations at `batch_size=128`** ($\sim 90\%$ of the total VRAM used).

Because **activations ($17.58\text{ GB}$) are never sharded** by DDP or FSDP, the three strategies only differ in how they store the $\sim 2.2\text{ GB}$ of model states and how many times they transmit $1P$ ($\approx 219\text{ MB}$ in `BF16`) per batch:

| Strategy | Sharded Across GPUs | Model States in VRAM / GPU ($2\text{ GPUs}$) | Collectives & Approx. Data Transmitted per Batch |
|----------|---------------------|----------------------------------------------|--------------------------------------------------|
| **DDP** (`DistributedDataParallel` / `NO_SHARD`) | Mini-batch (Data) | **$\sim 2.2\text{ GB}$** ($100\%$ replicated + $0.44\text{ GB}$ DDP bucket) | 1x `All-Reduce` in bwd ($\approx 2P \approx \mathbf{438\text{ MB}}$ in BF16 / $\mathbf{876\text{ MB}}$ in FP32) |
| **FSDP `SHARD_GRAD_OP`** (ZeRO-2) | Mini-batch + **Gradients + Optimizer states** | **$\sim 1.1\text{ GB}$** (weights unsharded in fwd/bwd; grads & opt. halved) | 1x `All-Gather` (fwd) + 1x `Reduce-Scatter` (bwd) ($\approx 2P \approx \mathbf{438\text{ MB}}$ in BF16) |
| **FSDP `FULL_SHARD`** (ZeRO-3) | Mini-batch + **Parameters + Gradients + Optimizer states** | **$\sim 1.0\text{ GB}$** (+ 2 active `BertLayer` buffers $\approx 0.18\text{ GB}$ with `BACKWARD_PRE`) | 2x `All-Gather` (fwd + bwd) + 1x `Reduce-Scatter` (bwd) ($\approx 3P \approx \mathbf{657\text{ MB}}$ in BF16, **$+50\%$**) |

> **Note on ZeRO-1**: **ZeRO-1** (sharding *only* optimizer states) is not implemented because PyTorch's `FSDP` `ShardingStrategy` API does not expose a ZeRO-1 option.

In both FSDP modes (`d2` and `d4`), we configure **`forward_prefetch=True`** and **`BackwardPrefetch.BACKWARD_PRE`**, which prefetches the next layer's parameters *before* the current layer's backward computation starts. This maximizes communication-computation overlap at the cost of increased memory overhead.

## Native PyTorch vs. Lightning Fabric

- **Native PyTorch (`d1_ddp_native.py`, `d2_fsdp_native.py`)**: Requires explicit setup of the distributed process group (`init_process_group`, `rank` device binding, `dist.barrier`), manual `DistributedSampler` wiring, `torch.autocast` contexts, and manual `DDP`/`FSDP` wrapping policies.
- **Lightning Fabric (`d3_ddp_fabric.py`, `d4_fsdp_fabric.py`)**: Abstracts process group initialization, device placement, `DistributedSampler` injection (`setup_dataloaders`), `bf16-mixed` precision, and gradient synchronization (`fabric.backward`) behind a unified API (`fabric.setup`), keeping the training loop identical between `DDPStrategy` (`d3`) and `FSDPStrategy` (`d4`).

## Measurement Methodology

We follow the **exact same methodology as `BASELINE`** (10 warmup steps, 100 measured steps, same FLOPs/MFU formulas with $212.28\text{ GFLOPs/sample}$ and $312\text{ TFLOP/s}$ A100 BF16 peak, and `torch.profiler` during warmup steps 3–7), adding `dist.barrier()` for multi-GPU timing synchronization and reporting maximum peak memory across ranks (`ReduceOp.MAX`).

## Instructions

```bash
# 1) Native PyTorch runs (d1 DDP, d2 FSDP ZeRO-2 & ZeRO-3) on 2x A100
sbatch launcher_1.sh

# 2) Lightning Fabric runs (d3 Fabric DDP, d4 Fabric FSDP ZeRO-2 & ZeRO-3) on 2x A100
sbatch launcher_2.sh
```

## Results

> In `BASELINE`, the batch size search (`a3-bs`) was performed *before* applying `torch.compile`, limiting `a4-compile` to `batch_size=128` (`19.33 GB`). Although `torch.compile` fuses kernels and reduces intermediate activation memory enough to fit `batch_size=256` inside the 40 GB A100, **better experimental throughput and MFU are obtained with `batch_size=128` than with `256`**, so `batch_size=128` per GPU is used across all distributed runs.

### NVIDIA_A100-PCIE-40GB (2 GPUs, `num_workers=16`, `batch_size=128`/GPU)

<table>
  <thead>
    <tr>
      <th>Tipo</th><th>Etapa</th><th>GPUs</th><th>batch / GPU</th><th>total samples/s</th><th>samples/s / GPU</th><th>speedup (vs a4)</th><th>mem pico (GB)</th><th>TFLOP/s tot (/GPU)</th><th>MFU (%)</th><th>loss final</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>normal</td><td>a4 compile</td><td>1</td><td>128</td><td>486.16</td><td>486.16</td><td>1.00x</td><td>19.33</td><td>103.20 (103.20)</td><td>33.08</td><td>1.7082</td></tr>
    <tr><td rowspan="3">dist. torch</td><td>d1 ddp</td><td>2</td><td>128</td><td>901.35</td><td>450.68</td><td>1.85x</td><td>20.18</td><td>191.34 (95.67)</td><td>30.66</td><td>1.4586</td></tr>
    <tr><td>d2 fsdp shard_grad_op</td><td>2</td><td>128</td><td>892.63</td><td>446.32</td><td>1.84x</td><td>19.27</td><td>189.48 (94.74)</td><td>30.37</td><td>1.3630</td></tr>
    <tr><td>d2 fsdp full_shard</td><td>2</td><td>128</td><td>891.97</td><td>445.99</td><td>1.83x</td><td>19.28</td><td>189.35 (94.67)</td><td>30.34</td><td>1.3949</td></tr>
    <tr><td rowspan="3">dist. fabric</td><td>d3 ddp</td><td>2</td><td>128</td><td>892.35</td><td>446.17</td><td>1.84x</td><td>20.61</td><td>189.42 (94.71)</td><td>30.36</td><td>1.4203</td></tr>
    <tr><td>d4 fsdp shard_grad_op</td><td>2</td><td>128</td><td>890.02</td><td>445.01</td><td>1.83x</td><td>19.44</td><td>188.93 (94.47)</td><td>30.28</td><td>1.4052</td></tr>
    <tr><td>d4 fsdp full_shard</td><td>2</td><td>128</td><td>889.27</td><td>444.64</td><td>1.83x</td><td>19.28</td><td>188.77 (94.39)</td><td>30.25</td><td>1.4500</td></tr>
  </tbody>
</table>

## Conclusions

### 1. DDP vs. ZeRO-2 (`SHARD_GRAD_OP`) vs. ZeRO-3 (`FULL_SHARD`)

- **Scaling Efficiency & MFU (1 GPU $\to$ 2 GPUs)**:
  Scaling from 1 GPU ($486.16\text{ samples/s}$, `33.08%` MFU) to 2 GPUs reaches **$901.35\text{ samples/s}$ in native DDP ($1.85\times$) and $892.35\text{ samples/s}$ in Fabric DDP ($1.84\times$, $\sim 92\text{--}93\%$ scaling efficiency)**, reducing per-GPU MFU slightly to `30.36–30.66%`.
  Each 2-GPU step of $128$ samples/GPU takes $\frac{128}{450.68} = \mathbf{284.0\text{ ms}}$ in native DDP ($\frac{128}{446.17} = \mathbf{286.9\text{ ms}}$ in Fabric DDP) compared to $\frac{128}{486.16} = \mathbf{263.3\text{ ms}}$ on 1 GPU. This **$\sim 21\text{--}23.6\text{ ms/step}$ ($\sim 8\%$) overhead** matches the **`~22.5 ms` of exposed NCCL synchronization wait time** measured in the profiler (`59.5 ms` total communication minus `37.0 ms` overlapped with backward computation).

- **Throughput across strategies (`DDP` vs. `ZeRO-2` vs. `ZeRO-3`)**:
  Although ZeRO-3 transfers $+50\%$ more data than ZeRO-2 (`~657 MB` vs. `~438 MB` per batch, adding an `All-Gather` in the backward pass), throughput drops by only **`~1.0%` in native (`901.35` $\to$ `892.63` $\to$ `891.97 samples/s`) and `~0.3%` in Fabric (`892.35` $\to$ `890.02` $\to$ `889.27 samples/s`)**, while ZeRO-2 and ZeRO-3 differ by `<0.1%`. Because the 12 `BertLayer` blocks in `BF16` total only $\sim 170\text{ MB}$ while computation at `batch_size=128` is heavy ($27.2\text{ TFLOPs/step}$), combining `forward_prefetch=True` with `BackwardPrefetch.BACKWARD_PRE` hides almost all extra collective communication behind Tensor Core execution.

- **Memory across strategies**:
  Because FSDP shards model states ($\sim 2.2\text{ GB}$) and not activations ($\sim 17.58\text{ GB}$, $\sim 90\%$ of VRAM used), peak memory drops by $\sim 0.9\text{--}1.33\text{ GB}$ from DDP to FSDP:
  - **DDP (`20.18–20.61 GB`) $\to$ ZeRO-2 (`19.27–19.44 GB`)**: Saves **$0.91\text{--}1.17\text{ GB}$** by removing the replicated DDP gradient bucket ($0.44\text{ GB}$) and sharding half of the optimizer and gradient states across the 2 GPUs.
  - **ZeRO-2 (`19.27–19.44 GB`) $\to$ ZeRO-3 (`19.28 GB`)**: Sharding half of the `BertLayer` weights in BF16 saves $0.085\text{ GB}$ ($\frac{1}{2} \times 85\text{ M} \times 2\text{ B}$), which is offset by `BACKWARD_PRE` holding two unsharded layer buffers simultaneously during backward, converging to **`19.28 GB`** in both native and Fabric (slightly below the 1-GPU `a4-compile` baseline of `19.33 GB`).

---

### 2. Native PyTorch vs. Lightning Fabric

- **Performance & Memory**: Both implementations achieve nearly identical throughput across all three strategies (`~1.0%` difference in DDP and `<0.3%` in FSDP) and the **exact same peak memory in ZeRO-3 (`19.28 GB`)** (`19.27 GB` vs. `19.44 GB` in ZeRO-2).
- **Code Complexity**: Lightning Fabric eliminates manual `torch.distributed` initialization, rank/device binding, `DistributedSampler` wiring, and `torch.autocast` contexts, allowing switching between DDP (`d3`) and FSDP (`d4`) without changing the training loop and with zero runtime penalty.

## Profiling

Traces captured with `torch.profiler` and visualized in TensorBoard.

<img src="img/fabric_ddp_overhead.png">

**`d3_fabric_ddp`, bs 128 (Synchronizing/Communication Overview).** Out of the `~59.5 ms` (`59,500 us`) of collective communication per step on `rank0`, **`~37.0 ms` ($62\%$, blue) is overlapped** with backward computation, leaving **`~22.5 ms` on `rank0` (pink)** and `<0.5 ms` on `rank1` of exposed synchronization wait time — matching the empirical step-time increase from 1 GPU to 2 GPUs ($286.9\text{ ms} - 263.3\text{ ms} = 23.6\text{ ms}$).

<img src="img/fsdp_full_shard_overhead.png">

**`d2_fsdp_full_shard` (ZeRO-3), bs 128 (Overview).** Even with full parameter, gradient, and optimizer sharding across 2 GPUs, GPU utilization remains saturated at **`99.32%`** (`92.9%` est. SM efficiency). GPU kernels represent **`99.42%`** of execution time (`~286 ms` on the main step bars in the breakdown, matching the empirical $\frac{128}{445.99} = 287.0\text{ ms/step}$), while `CPU Exec`, `Memcpy`, `Memset`, and `DataLoader` are ~0%.

<img src="img/fsdp_trace_overlap.png">

**`d2_fsdp_full_shard` (ZeRO-3), bs 128 (Trace View, single step).** The timeline of a single step (`ProfilerStep#2`, **`286.304 ms`**) shows the main compute stream (`stream 7`, executing forward and 12 `CallCompiledBackward` blocks) running concurrently with the FSDP/NCCL streams (`stream 33`, `37`, `41`). During backward, each layer's `FullyShardedDataParallel._post_backward_hook` (`3.025 ms`, on `stream 37`) overlaps directly with the `CallCompiledBackward` execution on `stream 7`, leaving only a short collective tail (`~18 ms`) exposed at the end of the step and explaining why ZeRO-3 loses `<0.1%` MFU vs. ZeRO-2 and `~0.3%` vs. DDP.
