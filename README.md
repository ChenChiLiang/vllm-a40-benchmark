# From Roofline to Reality: Benchmarking vLLM Decode on an NVIDIA A40

How fast *should* an LLM generate tokens on a given GPU, how fast does it *actually* go, and why do the two differ?
This project answers those questions for Qwen2.5-7B-Instruct served with vLLM on a single NVIDIA A40, using
back-of-the-envelope roofline estimates first and measurements second.

## Key findings

- **Batch-1 decode is memory-bound and reaches 78% of the bandwidth roofline.** FP16 runs at 35.6 tok/s against a theoretical 45.8 tok/s.
- **Batching is nearly free up to ~32 concurrent requests.** Per-request speed stays at ~35 tok/s while total throughput grows 31x.
- **INT4 (AWQ) is 3.1x faster at small batch, but the advantage disappears at large batch.** Speedup falls from 3.1x (batch 1) to 2.0x (batch 64) to 1.0x (batch 256), as the roofline model predicts.
- **Under a 30 tok/s per-user SLO, INT4 serves twice as many concurrent users** on the same GPU (~128 vs ~64).

## Setup

| Item | Value |
|---|---|
| GPU | 1x NVIDIA A40, 48 GB GDDR6, 696 GB/s, ~150 TFLOPS FP16 (tensor, dense) |
| Driver / CUDA | 565.57 / CUDA 12.7 driver, PyTorch 2.13 + cu129 |
| vLLM | 0.32.0 (V1 engine, CUDA graphs on, default settings) |
| Models | `Qwen/Qwen2.5-7B-Instruct` (FP16/BF16, 7.6B params, 15.2 GB) and `Qwen/Qwen2.5-7B-Instruct-AWQ` (INT4 weights, ~5.5 GB) |
| Workload | Synthetic prompts, 128 input tokens, 256 output tokens, `ignore_eos=True`, greedy |

## 1. Theory: what should we expect?

**Decode is memory-bound.** To produce one token, every weight must be read from GPU memory once. At batch 1:

```
time per token  ≈ weight bytes / memory bandwidth
FP16:  15.2 GB / 696 GB/s ≈ 21.8 ms  →  ~45.8 tok/s
INT4:   5.5 GB / 696 GB/s ≈  7.9 ms  →  ~126  tok/s
```

**Where does it become compute-bound?** The A40's ridge point is

```
peak FLOPS / bandwidth = 150 TFLOP/s / 0.696 TB/s ≈ 215 FLOP/byte
```

Each FP16 weight (2 bytes) is used for 2 FLOPs (multiply + add) per request in the batch, so the arithmetic intensity of
decode is roughly **batch size** FLOP/byte. With INT4 weights (0.5 byte), intensity is ~**4x batch size**, so INT4
should hit the compute ceiling about 4x earlier (around batch ~54 instead of ~215).

## 2. Experiment 1: batch-1 decode vs the roofline

`vllm bench latency --batch-size 1 --input-len 128 --output-len 256` (3 warmup + 10 measured iterations).

| | Theory | Measured | Efficiency |
|---|---|---|---|
| FP16 | 45.8 tok/s | **35.6 tok/s** (7.19 s / 256 tokens, p50–p99 spread < 2%) | 78% |
| AWQ INT4 | ~126 tok/s | **110.2 tok/s** (batch-1 point of the sweep below) | ~87% |

The remaining gap comes from achievable GDDR6 bandwidth being below the spec sheet, per-step CPU overhead (scheduling,
sampling, kernel launches) that matters most at batch 1, and KV-cache reads. Profiling these is future work.

## 3. Experiment 2 & 3: batch-size sweep, FP16 vs INT4

Same workload, batch size 1 → 256, one warmup run then one timed run per point
([`scripts/batch_sweep.py`](scripts/batch_sweep.py)).

![Per-request speed](figures/per_user_speed.png)

![Total throughput](figures/total_throughput.png)

| Batch | FP16 per-request | INT4 per-request | FP16 total | INT4 total | INT4 / FP16 |
|---|---|---|---|---|---|
| 1 | 35.8 | 110.2 | 36 | 110 | 3.08x |
| 8 | 34.6 | 106.2 | 277 | 849 | 3.07x |
| 16 | 33.7 | 100.0 | 539 | 1,600 | 2.97x |
| 32 | 34.3 | 87.4 | 1,098 | 2,796 | 2.55x |
| 64 | 31.8 | 64.2 | 2,038 | 4,107 | 2.02x |
| 128 | 27.5 | 37.1 | 3,525 | 4,753 | 1.35x |
| 256 | 20.3 | 20.6 | 5,186 | 5,262 | 1.01x |

*(tok/s; per-request = 256 output tokens / wall time; total = batch × per-request)*

![INT4 speedup](figures/int4_speedup.png)

### Analysis

**Batching.** For FP16, wall time barely moves from batch 1 (7.16 s) to batch 32 (7.46 s): each decode step reads the
weights once and serves every request in the batch, so throughput scales almost linearly. The curve bends around batch
64–128, earlier than the 215 ridge point, because (a) KV-cache reads grow with batch size and are not shared across
requests, and (b) achievable FLOPS is well below peak.

**Quantization.** INT4 cuts the bytes moved per step by ~3x, which shows up as a ~3x speedup while decode is
memory-bound. Because INT4's arithmetic intensity is ~4x higher, it reaches the compute ceiling much earlier: its
per-request speed starts falling at batch 16–32, versus 64 for FP16. AWQ is weight-only, so the matmuls still run in
FP16 (plus dequantization), and at batch 256 both models are compute-bound and deliver the same throughput.

**What this means for serving.** With a 30 tok/s per-user SLO, FP16 fits ~64 concurrent requests per A40 and INT4 fits
~128. Quantization's value is largest for latency-sensitive, low-to-medium concurrency deployments, and shrinks for
pure offline throughput at very large batch.

## Reproduce

```bash
conda create -n vllm python=3.12 -y && conda activate vllm
pip install uv
# Driver supports CUDA 12.x only, so use the cu129 build (default wheels are cu130)
uv pip install "vllm==0.32.0" --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129

export VLLM_USE_FLASHINFER_SAMPLER=0   # avoid FlashInfer JIT (system nvcc too old)
vllm bench latency --model Qwen/Qwen2.5-7B-Instruct --batch-size 1 --input-len 128 --output-len 256
python scripts/batch_sweep.py results/exp2_batch_sweep.json Qwen/Qwen2.5-7B-Instruct
python scripts/batch_sweep.py results/exp3_awq_sweep.json Qwen/Qwen2.5-7B-Instruct-AWQ
python scripts/plot.py .
```

## Limitations

- Synthetic prompts with fixed lengths; real traffic has variable prompt and output lengths and random arrival times.
- One timed run per sweep point (batch-1 latency used 10 runs and varied < 2%).
- Offline `LLM.generate` timing includes prefill (128 tokens × batch), which adds a small amount at large batch.
- The "30 tok/s SLO" capacity is read off a coarse power-of-two grid.

## Next steps

- [ ] Profile batch-1 decode with PyTorch Profiler / Nsight Systems to attribute the 22% gap
- [ ] Online serving benchmark (`vllm bench serve`) with realistic request traces: TTFT, TPOT, goodput
- [ ] Chunked prefill size vs TTFT/TPOT trade-off
- [ ] Prefix caching on/off with a shared system prompt
- [ ] Tensor parallelism across 2x A40
- [ ] Trace one request through the vLLM codebase and write up the architecture
