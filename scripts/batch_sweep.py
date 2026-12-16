import time, json, sys
from vllm import LLM, SamplingParams
llm = LLM(model=sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-7B-Instruct", gpu_memory_utilization=0.9)
IN, OUT = 128, 256
sp = SamplingParams(max_tokens=OUT, ignore_eos=True, temperature=0)
results = []
for bs in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    prompts = [{"prompt_token_ids": [100 + (i * 7 + j) % 5000 for j in range(IN)]} for i in range(bs)]
    llm.generate(prompts, sp, use_tqdm=False)  # warmup
    t = time.perf_counter(); llm.generate(prompts, sp, use_tqdm=False); dt = time.perf_counter() - t
    r = {"batch": bs, "seconds": round(dt, 3), "total_tok_s": round(bs * OUT / dt, 1), "per_user_tok_s": round(OUT / dt, 1)}
    print("RESULT", json.dumps(r), flush=True); results.append(r)
json.dump(results, open(sys.argv[1], "w"), indent=1)
