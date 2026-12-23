S=~/data/exp/scripts/serve_exp.sh
export BENCH_DATA="--dataset-name random --random-prefix-len 1024 --random-input-len 256 --random-output-len 256 --random-range-ratio 0.5"
R="1 2 4 6 8 12 inf"
$S v3_prefix_on "$R" || exit 1; sleep 5
$S v3_prefix_off "$R" --no-enable-prefix-caching || exit 1
echo ALL_DONE
