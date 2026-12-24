# From Roofline to Reality: Benchmarking vLLM Decode on an NVIDIA A40

How fast *should* an LLM generate tokens on a given GPU, how fast does it *actually* go, and why do the two differ?
This project answers those questions for Qwen2.5-7B-Instruct served with vLLM on a single NVIDIA A40, using
back-of-the-envelope roofline estimates first and measurements second.

## Key findings

- **Batch-1 decode is memory-bound and reaches 78% of the bandwidth roofline.** FP16 runs at 35.6 tok/s against a theoretical 45.8 tok/s.
- **Batching is nearly free up to ~32 concurrent requests.** Per-request speed stays at ~35 tok/s while total throughput grows 31x.
- **INT4 (AWQ) is 3.1x faster at small batch, but the advantage disappears at large batch.** Speedup falls from 3.1x (batch 1) to 2.0x (batch 64) to 1.0x (batch 256), as the roofline model predicts.
- **Under a 30 tok/s per-user SLO, INT4 serves twice as many concurrent users** on the same GPU (~128 vs ~64).
- **Under realistic online traffic, throughput and goodput diverge.** Pushing more load raises throughput to 3.9 req/s, but requests meeting the SLO (TTFT < 1 s, TPOT < 50 ms) peak at 1.8 req/s and then collapse to 0 as TTFT explodes from queueing.
- **The chunked-prefill token budget is a real trade-off.** A 256-token budget keeps the worst inter-token stall at 89 ms but cuts capacity to 2.4 req/s; an 8192-token budget reaches 4.1 req/s but stalls ongoing streams for up to 0.5–1.1 s.
- **Prefix caching raises capacity 2.5x when requests share a 1,024-token prefix** (3.1 → 7.8 req/s), halves TTFT at low load, and moves peak goodput from 1.4 to 3.3 req/s.
- **Saturated MFU is ~50% in both offline and online tests**, which makes capacity roughly predictable: calibrated on Experiment 4, it predicted 3.2 req/s for the uncached workload of Experiment 6, against 3.12 measured. It overestimated the cached case (9.6 predicted, 7.8 measured).
- **A benchmarking pitfall:** reusing the same random prompts across runs gave a 99% prefix-cache hit rate and overstated capacity by 2.4x. All reported serving numbers use fresh prompts for every load level.

For how the scheduler and KV cache work inside vLLM, see [How vLLM Schedules a Request](docs/ARCHITECTURE.md).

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

## 4. Experiment 4: online serving under realistic load

The offline sweeps above control the batch size directly. A real service controls nothing: requests arrive at random
times with different lengths, and vLLM's scheduler decides the batch every step (continuous batching).

**Setup.** `vllm serve` (default settings, prefix caching on, chunked prefill on with the default 2048-token budget) and
`vllm bench serve` with Poisson arrivals at 1–16 req/s and "all at once". Each run sends 200 requests with
512–1536 input tokens and 128–384 output tokens, preceded by a warmup run so Triton JIT compilation does not land
in the measurement. **Goodput** counts requests with TTFT < 1 s and TPOT < 50 ms (≥ 20 tok/s per user).
([`scripts/serve_exp.sh`](scripts/serve_exp.sh))

![Online load sweep](figures/serving_load_sweep.png)

| Offered (req/s) | Completed (req/s) | Goodput (req/s) | TTFT p50 | TPOT p50 |
|---|---|---|---|---|
| 1 | 0.96 | 0.96 | 0.23 s | 34 ms |
| 2 | 1.82 | **1.77** | 0.26 s | 39 ms |
| 4 | 3.11 | 0.14 | 0.59 s | 74 ms |
| 6 | 3.58 | 0 | 1.2 s | 122 ms |
| 8 | 3.82 | 0 | 3.7 s | 116 ms |
| all at once | **3.90** | 0 | 14.5 s | 123 ms |

### Analysis

- **TPOT breaks first, then TTFT.** Chunked prefill admits new prompts quickly, so TTFT stays low while each step gets
  heavier and ongoing streams slow down. Once offered load exceeds capacity (~4 req/s), requests queue and TTFT grows
  without bound.
- **Utilization at saturation.** The GPU processes 3.9 × 1,280 ≈ 5,000 tokens/s ≈ 76 TFLOPS, i.e. ~51% MFU, close to
  the offline batch-256 run (53%). This is a measurement, not a prediction; Experiment 6 uses it as a calibrated ceiling
  and tests it on a different workload.
- **Little's law** explains the batch the scheduler sees: at 2 req/s with ~10 s per request, about 20 requests are in
  flight.

### Pitfall: accidental prefix-cache hits

A first version of this sweep reused the same random seed for every load level, so every run after the first sent
identical prompts. The server log showed a **99.2% prefix-cache hit rate**: prefill was skipped and capacity looked like
9.25 req/s instead of 3.9 (2.4x overstated). Those invalid results are kept in
[`results/serving/invalid_prefix_cache_reuse/`](results/serving/invalid_prefix_cache_reuse/) for reference. Experiment 6
measures prefix caching deliberately.

## 5. Experiment 5: chunked prefill token budget

`max_num_batched_tokens` caps the tokens processed per scheduler step, **including the decode tokens of requests already
generating**. Long prompts are split into chunks that fit the remaining budget. Same workload as Experiment 4,
budgets 256 / 1024 / 2048 / 8192, offered load 2–8 req/s.

![Chunked prefill trade-off](figures/chunked_prefill_tradeoff.png)

| Budget | TTFT p50 @ 2 req/s | p99 inter-token latency @ 4 req/s | Max throughput |
|---|---|---|---|
| 256 | 431 ms | **89 ms** | 2.4 req/s |
| 1024 | 271 ms | 210 ms | 3.2 req/s |
| 2048 (default) | 246 ms | 331 ms | 3.8 req/s |
| 8192 | 253 ms | 484 ms (1.1 s @ 8 req/s) | **4.1 req/s** |

### Analysis

- **Small budget → slower first token.** A 1,024-token prompt needs several steps to finish prefill, and each chunk
  must wait for the previous one because later tokens attend to earlier KV.
- **Large budget → stalls for everyone else.** A whole long prompt lands in one step, so that step takes hundreds of ms
  and every streaming user sees the text freeze.
- **Small budget also costs capacity.** With ~60 requests decoding, a 256 budget leaves under 200 tokens per step for
  prefill, so new requests queue (TTFT p50 reaches 8 s at 4 req/s).
- **Control.** The 2048 run matches the default-config run of Experiment 4 (3.12 vs 3.11 req/s at 4 req/s offered),
  as expected: the vLLM source sets 2048 as the API server default for GPUs with less than 70 GiB of memory.
- **Takeaway.** Chat products that care about smooth streaming should lean smaller; throughput-oriented batch jobs
  should lean larger.

## 6. Experiment 6: prefix caching with a shared system prompt

Every request starts with the same 1,024-token prefix (a long system prompt), followed by 128–384 unique tokens, and
generates 128–384 tokens. The same prompts are sent to a server with prefix caching on (the default) and off
(`--no-enable-prefix-caching`). ([`scripts/run_exp6_prefix.sh`](scripts/run_exp6_prefix.sh))

![Prefix caching](figures/prefix_caching.png)

| Offered (req/s) | Completed, off / on | Goodput, off / on | TTFT p50, off / on | TPOT p50, off / on |
|---|---|---|---|---|
| 1 | 0.96 / 0.96 | 0.96 / 0.96 | 250 / 119 ms | 36 / 30 ms |
| 2 | 1.81 / 1.83 | **1.37** / 1.83 | 274 / 119 ms | 43 / 31 ms |
| 4 | 2.88 / 3.30 | 0 / **3.30** | 1.0 / 0.14 s | 119 / 37 ms |
| 6 | 3.08 / 4.43 | 0 / 2.37 | 2.6 / 0.20 s | 149 / 48 ms |
| 8 | 3.11 / 5.25 | 0 / 1.05 | 7.9 / 0.26 s | 143 / 61 ms |
| 12 | 3.14 / 6.24 | 0 / 0.44 | 11.7 / 0.34 s | 148 / 70 ms |
| all at once | 3.12 / **7.82** | 0 / 0 | 20.0 / 4.4 s | 146 / 64 ms |

### Predicted vs measured

Predictions were made before seeing the results, using ~75 TFLOPS of usable compute (from Experiment 4) and
15.2 GFLOP per token.

| | Tokens computed per request | Predicted capacity | Measured |
|---|---|---|---|
| Caching off | 1,024 + 256 + 256 = 1,536 | 3.2 req/s | 3.12 req/s |
| Caching on | 256 + 256 = 512 | 9.6 req/s | 7.82 req/s |

### Analysis

- **Without caching, the compute model works.** The prediction is within 3%.
- **With caching, it is too optimistic.** Two untested explanations: caching skips prefill compute, but every decode step
  still reads the KV of the shared prefix for each request; and with only 200 requests, the batch shrinks as the run
  drains, which lowers average throughput.
- **TTFT falls by about half, not by 5x.** Prefill work drops from 1,280 to 256 tokens, but TTFT also contains costs that
  do not scale with prompt length.
- **Ongoing streams benefit too.** With less prefill mixed into each step, TPOT at 4 req/s drops from 119 to 37 ms.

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

# Online serving (Experiments 4-5): each call starts and stops its own server
bash scripts/run_exp4_5_v3.sh
python scripts/plot_serving.py .

# Prefix caching (Experiment 6)
bash scripts/run_exp6_prefix.sh
python scripts/plot_prefix.py .
```

## Limitations

- Synthetic prompts with fixed lengths; real traffic has variable prompt and output lengths and random arrival times.
- One timed run per sweep point (batch-1 latency used 10 runs and varied < 2%).
- Offline `LLM.generate` timing includes prefill (128 tokens × batch), which adds a small amount at large batch.
- The "30 tok/s SLO" capacity is read off a coarse power-of-two grid.
- Online runs use 200 requests per load level and a single run each, so ramp-up and drain affect the averages; the other GPU in the server was occasionally used by another workload (light, separate CPU socket and PCIe root).
- The model's `generation_config.json` enables repetition penalty and top-p in the server experiments, which adds a little sampling cost compared to the greedy offline runs.

## Next steps

- [ ] Profile batch-1 decode with PyTorch Profiler / Nsight Systems to attribute the 22% gap
- [x] Online serving benchmark (`vllm bench serve`): TTFT, TPOT, goodput
- [x] Chunked prefill size vs TTFT/TPOT trade-off
- [x] Prefix caching on/off with a shared system prompt
- [ ] INT4 under online load: does quantization move the goodput peak?
- [ ] Tensor parallelism across 2x A40
- [x] Trace one request through the vLLM codebase: [How vLLM Schedules a Request](docs/ARCHITECTURE.md)
