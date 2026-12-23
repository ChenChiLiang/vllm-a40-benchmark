#!/bin/bash
# usage: serve_exp.sh TAG "RATES" [extra vllm serve args...]
# Starts its own server on GPU1 (aborts if GPU1 busy), unique prompts per run (no prefix-cache reuse across runs), stops server after.
source /usr/local/miniconda3/etc/profile.d/conda.sh && conda activate vllm
export HF_HOME=~/data/hf CUDA_VISIBLE_DEVICES=1 VLLM_USE_FLASHINFER_SAMPLER=0
TAG=$1; RATES=$2; shift 2
USED=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
if [ "$USED" -gt 1000 ]; then echo "GPU1 busy (${USED} MiB) - abort"; exit 1; fi
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8011 --gpu-memory-utilization 0.9 "$@" > ~/logs/serve_$TAG.log 2>&1 &
SP=$!; trap "kill $SP 2>/dev/null" EXIT
OUT=~/data/exp/results_serve/$TAG; mkdir -p $OUT
until curl -s 127.0.0.1:8011/v1/models >/dev/null; do sleep 5; done
B="vllm bench serve --backend vllm --base-url http://127.0.0.1:8011 --model Qwen/Qwen2.5-7B-Instruct ${BENCH_DATA:---dataset-name random --random-input-len 1024 --random-output-len 256 --random-range-ratio 0.5} --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --goodput ttft:1000 tpot:50"
$B --num-prompts 300 --request-rate inf --seed 999 >/dev/null 2>&1   # warmup (JIT)
SEED=1000
for RATE in $RATES; do
  SEED=$((SEED+1))
  $B --num-prompts 200 --request-rate $RATE --seed $SEED --save-result --result-dir $OUT --result-filename rate_${RATE}.json > /dev/null 2>&1
  echo "=== $TAG rate $RATE done"
done
echo "$TAG DONE"
