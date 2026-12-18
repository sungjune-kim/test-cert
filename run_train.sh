#!/usr/bin/env bash

# Run all six scenes concurrently on one GPU for each seed.
# Seeds are processed one batch at a time. Override GPU_ID to select another GPU.
set -u

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
gpu_id=${GPU_ID:-1}
scenes=(chair ficus hotdog lego materials mic)

for seed in {0..2}; do
    echo "========================================"
    echo "Running all scenes with seed ${seed} on GPU ${gpu_id}"
    echo "========================================"

    pids=()
    for scene in "${scenes[@]}"; do
        echo "Starting ${scene} with seed ${seed}"
        CUDA_VISIBLE_DEVICES="${gpu_id}" python main_nerf_watermark.py \
            "data/nerf_synthetic/watermark_tifs/${scene}/${scene}_16bit_watermarked" \
            --workspace "outputs/${scene}_16bit_watermarked_${seed}" \
            -O \
            --bound 1.0 \
            --scale 0.8 \
            --dt_gamma 0 \
            --patch_size 2 \
            --seed "${seed}" &
        pids+=("$!")
    done

    failed=0
    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then
            echo "Finished ${scenes[$i]} with seed ${seed}"
        else
            echo "Failed ${scenes[$i]} with seed ${seed}" >&2
            failed=1
        fi
    done

    if (( failed )); then
        echo "Stopping after failures in seed ${seed}" >&2
        exit 1
    fi
done
