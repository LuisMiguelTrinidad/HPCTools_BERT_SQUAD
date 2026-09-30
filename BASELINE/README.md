# BASELINE - BERT-base + SQuAD -- single GPU

Lab AI - HPC Tools, Deliverable 1. 

Fine-tuning of `bert-base-uncased` over SQuAD in a **single GPU**, measured in a **NVIDIA A100 40 GB**. Aditionally, the same measurements are taken on a **RTX 3070 8 GB** to compare a server GPU and a consumer GPUs of the same generation (Ampere).

Incremental optimizations are applied over a _naive_ implementation, following the directives of the slides provided on the GPU training session. The optimizations are described in the next section

## Content

| Training files | Description                                                                                              |
|----------------|----------------------------------------------------------------------------------------------------------|
| `a0_naive.py`  | `Run #1` - baseline: FP32, `num_workers=0`, no `pin_memory`, sync memory transfers                       |
| `a1_in-pip.py` | `Run #2` - fixed data pipeline: `num_workers` = $N_{cores} / 2$, `pin_memory=True`, `non_blocking=True`, `prefetch_factor=4`  |
| `a2-bf16.py`   | `Run #3` - `torch.autocast('cuda', dtype=torch.bfloat16)` (forward + loss)                               |
| `a3-bs.py`     | `Run #4` - duplicate `--batch_size` until it doesn't fit in memory                                       |
| `a4-compile.py`| `Run #5` - `torch.compile(model)` with the best batch size found                                         |

| Auxiliary files              | Description                                                                                |
|------------------------------|--------------------------------------------------------------------------------------------|
| `common_data.py`             | `parse_args`, tokenization and theoretical peak performance of the GPUs                    |
| `prefetch.py`                | Downloads model, tokenizer and dataset to the HF cache                                     |
| `run_all.slurm`              | Self-contained SLURM job (one A100 node; also runs locally with `bash`). Runs the five measurements in order, stores the logs in `results/<GPU>/` and generates the tables. Arguments: `[BS0] [ENV ` |
| `summarize.py`               | Converts logs into markdown tables (`results/RESULTS.md`)                                  |
| `requirements.txt`           | Python dependencies                                                                        |

## Measurement methodology
All scripts share the basic structure, which is as follows:

- **10 warmup steps** (not timed, they absorb compilation time in `a4`). 
- **100 measured steps**, using `torch.cuda.synchronize` before and after starting/stopping the chrono. Loss is stored without `.item()` to avoid synchronization.
- `drop_last=True`, and dataset is reduced to `110 * batch_size` features.
- Metrics: **samples/s**, **peak memory usage** (`max_memory_allocated`), **TFLOP/s**, **MFU** and **final loss**.
- **MFU** = Achieved TFLOP/s / theoretical peak dense TFLOP/s. Theoretical peaks used (`PEAKS` in `common_data.py`, chosen based on the detected GPU). Steps `a0` and `a1` use `FP32`, whilst `a2-a4` use `BF16`
- FLOPs per step are calculated using the following formula:

$$
\begin{rcases}
F_{\text{dense layer}} &= 6 N \cdot B \cdot S \\
F_{\text{Attention layer}} &= 12 L \cdot S^2 \cdot d \cdot B
\end{rcases} \implies F_{\text{step}} = B \cdot S \left( 6N + 12L \cdot S \cdot d \right)
$$

Where:
- $S$: Sequence length (384).
- $d$: Hidden dimension (768).
- $B$: Batch size.
- $L$: Number of layers (12).
- $N$: Number of model parameters associated with dense operations (embeddings excluded).

The peak TFLOP/s and the memory bandwidth of both GPUs are described in the following table:

| GPU             | FP32 TFLOP/s | BF16 Tensor Cores TFLOP/s | Memory Bandwidth (GB/s) |
|-----------------|--------------|---------------------------|-------------------------|
| A100 PCIe 40 GB | 19.50        |                       312 |                    1555 |
| RTX AORUS 3070  | 21.73        |                     43.45 |                     448 |

- **Profiling**: in every script `torch.profiler` (CPU + CUDA, `record_shapes`) captures 5 steps inside the warmup (steps 3-7), so it does not affect the 100 measured steps. The traces are stored in `results/<GPU>/log/<run>/` and can be visualized with `tensorboard --logdir results/<GPU>/log` (requires `torch-tb-profiler`).

## Instructions
**Requirement:** a Python environment (venv) with `torch` (CUDA) and the packages in `requirements.txt` (`transformers`, `datasets`, `tensorboard`, `torch-tb-profiler`).
```bash
# 1) Login node, once and with the environment activated to avoid wasting compute node time
python prefetch.py

# 2) A100 (FT3): starting batch size 1 and path of the environment
sbatch run_all.slurm 1 "$STORE/mypython"

# 3) RTX 3070, local (no SLURM), with the environment already activated: starting batch size 1
bash run_all.slurm 1
```

## Results

### NVIDIA_GeForce_RTX_3070
<table>
  <thead>
    <tr>
      <th>Etapa</th><th>num_workers</th><th>batch</th><th>samples/s</th><th>speedup</th><th>mem pico (GB)</th><th>TFLOP/s</th><th>MFU (%)</th><th>loss final</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>a0 naive</td><td>0</td><td>1</td><td>26.53</td><td>1.00x</td><td>1.77</td><td>5.63</td><td>25.91</td><td>2.6794</td></tr>
    <tr><td>a1 in-pip</td><td>8</td><td>1</td><td>26.61</td><td>1.00x</td><td>1.77</td><td>5.65</td><td>26.00</td><td>3.1180</td></tr>
    <tr><td>a2 bf16</td><td>8</td><td>1</td><td>43.12</td><td>1.63x</td><td>1.77</td><td>9.15</td><td>21.07</td><td>2.9375</td></tr>
    <tr>
      <td rowspan="6">a3 bs</td>
      <td>8</td><td>2</td><td>58.80</td><td>2.22x</td><td>1.88</td><td>12.48</td><td>28.73</td><td>4.3516</td>
    </tr>
    <tr><td>8</td><td>4</td><td>76.75</td><td>2.89x</td><td>2.23</td><td>16.29</td><td>37.49</td><td>1.8193</td></tr>
    <tr><td>8</td><td>8</td><td>88.73</td><td>3.34x</td><td>2.82</td><td>18.84</td><td>43.35</td><td>1.9807</td></tr>
    <tr><td>8</td><td>16</td><td>97.68</td><td>3.68x</td><td>4.09</td><td>20.74</td><td>47.72</td><td>2.3293</td></tr>
    <tr><td>8</td><td>32</td><td>103.69</td><td>3.91x</td><td>6.64</td><td>22.01</td><td>50.66</td><td>1.7519</td></tr>
    <tr><td>8</td><td>64</td><td>OOM/fail</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
    <tr><td>a4 compile</td><td>8</td><td>32</td><td>121.16</td><td>4.57x</td><td>5.98</td><td>25.72</td><td>59.19</td><td>1.7744</td></tr>
  </tbody>
</table>

### NVIDIA_A100-PCIE-40GB
<table>
  <thead>
    <tr>
      <th>Etapa</th><th>num_workers</th><th>batch</th><th>samples/s</th><th>speedup</th><th>mem pico (GB)</th><th>TFLOP/s</th><th>MFU (%)</th><th>loss final</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>a0 naive</td><td>0</td><td>1</td><td>37.53</td><td>1.00x</td><td>1.77</td><td>7.97</td><td>40.85</td><td>2.9954</td></tr>
    <tr><td>a1 in-pip</td><td>32</td><td>1</td><td>38.46</td><td>1.02x</td><td>1.77</td><td>8.16</td><td>41.87</td><td>2.3194</td></tr>
    <tr><td>a2 bf16</td><td>32</td><td>1</td><td>31.59</td><td>0.84x</td><td>1.77</td><td>6.71</td><td>2.15</td><td>3.0625</td></tr>
    <tr>
      <td rowspan="8">a3 bs</td>
      <td>32</td><td>2</td><td>63.94</td><td>1.70x</td><td>1.88</td><td>13.57</td><td>4.35</td><td>4.5312</td>
    </tr>
    <tr><td>32</td><td>4</td><td>124.46</td><td>3.32x</td><td>2.23</td><td>26.42</td><td>8.47</td><td>2.1191</td></tr>
    <tr><td>32</td><td>8</td><td>230.92</td><td>6.15x</td><td>2.84</td><td>49.02</td><td>15.71</td><td>2.5891</td></tr>
    <tr><td>32</td><td>16</td><td>333.13</td><td>8.88x</td><td>4.10</td><td>70.72</td><td>22.67</td><td>2.4076</td></tr>
    <tr><td>32</td><td>32</td><td>375.19</td><td>10.00x</td><td>6.64</td><td>79.64</td><td>25.53</td><td>1.6971</td></tr>
    <tr><td>32</td><td>64</td><td>398.38</td><td>10.61x</td><td>11.72</td><td>84.57</td><td>27.10</td><td>1.6588</td></tr>
    <tr><td>32</td><td>128</td><td>412.50</td><td>10.99x</td><td>21.92</td><td>87.56</td><td>28.07</td><td>1.9942</td></tr>
    <tr><td>32</td><td>256</td><td>OOM/fail</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
    <tr><td>a4 compile</td><td>32</td><td>128</td><td>486.16</td><td>12.95x</td><td>19.33</td><td>103.20</td><td>33.08</td><td>1.7082</td></tr>
  </tbody>
</table>

## Analisis

- `a1:` changing the data pipeline yields almost no result, this is mostly due to the fact that at the initial configuration of`batch_size=1`, the main constraint is in batch size.

- `a2:` just switching from fp32 to bf16 yields almost no improvement in the 3070, and negative improvement in the a100. This is due to the fact that with the small batch size, tensor cores need to pad to compute, therefore, wasting compute power on padded data.

- `a3:` this is the most significant change, as it allows to fully exploit the previous optimizations. In the a100, samples/s increases 13.1x over a2, whilst in the rtx 3070, that value is smaller, with just 2.4x, mainly due to memory capacity constraints .

- `a4:` with trivial changes in a single line, the rtx 3070 managed to speed up 14%, whilst the a100 archieved 1 17.9% increase in bandwith 


- **A100 vs RTX 3070:** this comparison yielded interesting results. Specifically, the A100 has:
  - 5x the memory capacity of the 3070
  - ~3x the bandwith of the 3070
  - ~7.2x the bf16 max TFLOPS
  - ~0.89x the fp32

  This results in similar results in the early stages, with the A100 archieving 37.53 samples/s against the 26.53 of the 3070. However, as more optimizations are applied, the bandwith gap, and the bf16 gap are made evident, with the A100 archiving ~4x the performance of the 3070. 

## Profiling

Traces captured with `torch.profiler` and visualized in TensorBoard (A100).

<img src="img/a4_a100_overview.png">

**`a4-compile`, bs 128 (Overview).** The GPU is saturated: GPU utilization 99.4% and kernels take 99.4% of the step time, while `DataLoader`, `Memcpy` and `Runtime` are ~0%. The CPU side is not a bottleneck, so any remaining inefficiency is inside the kernels.

<img src="img/a4_a100_kernels.png">

**`a4-compile`, bs 128 (Kernel view, ten most expensive kernels).** BF16 GEMMs (`ampere_bf16_s16816gemm`) take 53% of the time, attention (`fmha_cutlass`) 38% (backward 27.8%, forward 10.4%) and the fused Triton kernels (LayerNorm, dropout) 9%. TensorBoard reports 44.8% of the time on tensor cores, but it classifies by kernel name and flags the attention kernels as not using them, so it is a lower bound (not verified with Nsight Compute). The attention backward is the single most expensive kernel.

<img src="img/a2_a100_bs1_overview.png">

**`a2-bf16`, bs 1 (Overview).** The opposite case: GPU utilization is only 33.1%; of an average step of ~35 ms (profiler overhead included), kernels take 31%, while `CPU Exec` takes 54.7% and `Other` 14.2%. The GPU waits for the CPU to launch kernels, which explains why BF16 is slower than FP32 at bs 1 (MFU 2%). TensorBoard itself recommends increasing the batch size, which is what `a3` does.
