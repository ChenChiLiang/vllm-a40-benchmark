S=~/data/exp/scripts/serve_exp.sh
$S v3_default "1 2 4 6 8 12 16 inf" || exit 1; sleep 5
for M in 256 1024 2048 8192; do $S v3_mbt$M "2 4 6 8" --max-num-batched-tokens $M || exit 1; sleep 5; done
echo ALL_DONE
