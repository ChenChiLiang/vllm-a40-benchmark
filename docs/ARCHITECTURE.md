# How vLLM Schedules a Request

A walk through the scheduling and KV cache code that explains the results in the [benchmark README](../README.md).
Based on reading the source of **vLLM 0.32.0**, the version used in the experiments. Paths are relative to `vllm/`.

## The path of a request

```mermaid
flowchart TD
    A["API server<br/>v1/engine/async_llm.py"] --> B["Engine core loop<br/>v1/engine/core.py"]
    B --> C["Scheduler.schedule()<br/>v1/core/sched/scheduler.py"]
    C <--> D["KV cache manager and block pool<br/>v1/core/kv_cache_manager.py, block_pool.py"]
    C --> E["Model runner on the GPU<br/>v1/worker/gpu_model_runner.py"]
    E --> F["Scheduler.update_from_output()"]
    F -->|next step| B
    F --> G["Output processor<br/>v1/engine/output_processor.py"]
    G --> H["Tokens streamed to the user"]
```

Each pass through the engine loop is one *step*: schedule, run the model once, update the state. `EngineCore.step()` shows
this most clearly. A variant, `step_with_batch_queue()`, can schedule the next batch before the previous one has finished.

## 1. The scheduler has no prefill or decode phase

The vLLM scheduler does not have separate prefill and decode phases. Instead, for each request it only tracks two numbers:
the total number of tokens and the number of tokens already computed. A new request has a large gap between the two, which
is what we call prefill; a generating request has a gap of just one token, which is decode. When the gap exceeds the token
budget of a step, the scheduler splits it into chunks and processes one chunk per step. This is called chunked prefill.

**Example.** With a budget of 256 and 56 requests decoding, a new 1,000-token prompt gets 256 − 56 = 200 tokens per step,
so its first token appears after 5 steps. This is why the 256-token budget had the lowest capacity in Experiment 5.

*Code: `Scheduler.schedule()`. Running requests are scheduled first, then waiting ones. The budget is
`max_num_batched_tokens`; for an API server on a GPU with less than 70 GiB of memory it defaults to 2048
(`get_batch_defaults()` in `engine/arg_utils.py`).*

## 2. KV cache memory is a pool of reference-counted blocks

vLLM manages KV cache memory in fixed-size blocks. Each block has a reference count, `ref_cnt`, which is updated by three
operations. `get_new_blocks` takes a block from the free queue and sets its `ref_cnt` to 1 when a request needs more
space. `touch` increments `ref_cnt` when a request hits the prefix cache. `free_blocks` decrements it when a request
finishes, and the block returns to the free queue once `ref_cnt` reaches 0.

A freed block keeps its contents, so a new request with the same prefix can reuse them directly. When space runs out, the
least recently used freed block is overwritten first. The prefix cache therefore needs no memory of its own: it lives in
blocks that nobody is currently using.

*Code: `BlockPool` in `v1/core/block_pool.py`.*

## 3. Prefix caching works through chained hashes

Each block is identified by a hash of its own tokens and the hash of the previous block. Since each hash includes the
previous one, two blocks with the same hash share the same content from the start of the prompt up to that block. This
matters because the K and V of a token depend on everything before it. Prefix caching relies on this: the scheduler looks
up blocks from the beginning and stops at the first miss, since every later block must miss as well.

**Practical consequence.** Put fixed content first and variable content last. With 16-token blocks, a 1,024-token system
prompt followed by the user's name reuses 64 blocks across users. With the name first, it reuses none.

*Code: `hash_block_tokens()` in `v1/core/kv_cache_utils.py`; `FullAttentionManager.find_longest_cache_hit()` in
`v1/core/single_type_kv_cache_manager.py`.*

## 4. When memory runs out, the newest request is preempted

When no free blocks are left, the scheduler preempts the most recently added request. Its blocks are released, and the
request goes back to the front of the waiting queue. Its tokens are kept, including the ones already generated, but their
K and V must be recomputed. When enough blocks are free again, the prompt and the generated tokens are prefilled together
as one longer prompt, and generation continues from where it stopped.

**Example.** A request with a 1,000-token prompt and 300 generated tokens has 1,300 tokens to recompute, or fewer if some of
its blocks are still in the prefix cache. The user does not lose any text, but sees the stream pause.

No separate recovery path is needed. Preemption sets the number of computed tokens to 0, and the rule from section 1 does
the rest.

*Code: `Scheduler._preempt_request()`. This describes the default first-come, first-served policy; with the priority policy,
the lowest-priority request is preempted instead.*
