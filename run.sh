#!/usr/bin/env bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"

export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
scenes=(chair ficus hotdog lego materials mic)

run_scene() {
    local phase=$1 seed=$2 scene=$3
    local dataset="data/nerf_synthetic/watermark_tifs/${scene}/${scene}_16bit_watermarked"
    local extra=()
    if [[ $phase == test ]]; then
        cp "$dataset/transforms_test.json" "$dataset/transforms_test_watermark.json"
        extra+=(--test)
    fi

    python main_nerf_watermark.py "$dataset" \
        --workspace "outputs/${scene}_16bit_watermarked_${seed}" \
        -O --bound 1.0 --scale 0.8 --dt_gamma 0 --patch_size 2 \
        --seed "$seed" --scene "$scene" "${extra[@]}"
}

for seed in 0 1 2; do
    for phase in train test; do
        echo "$phase seed $seed on GPU $CUDA_VISIBLE_DEVICES"
        pids=()
        for scene in "${scenes[@]}"; do
            run_scene "$phase" "$seed" "$scene" &
            pids+=("$!")
        done

        failed=0
        for i in "${!pids[@]}"; do
            if ! wait "${pids[i]}"; then
                echo "$phase failed for ${scenes[i]} with seed $seed" >&2
                failed=1
            fi
        done
        if (( failed )); then
            exit 1
        fi
    done
done
