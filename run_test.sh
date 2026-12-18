#!/usr/bin/env bash

set -u

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
gpu_id=${GPU_ID:-0}

seed=0

if (( $# == 0 )); then
    set -- chair ficus hotdog lego materials mic
fi

pids=()
running_scenes=()
failed=0

for scene in "$@"; do
    echo "Starting ${scene} with seed ${seed} on GPU ${gpu_id}"

    dataset_path=data/nerf_synthetic/watermark_tifs/${scene}/${scene}_16bit_watermarked
    if ! cp "${dataset_path}/transforms_test.json" "${dataset_path}/transforms_test_watermark.json"; then
        echo "Failed to prepare ${scene}" >&2
        failed=1
        continue
    fi

    CUDA_VISIBLE_DEVICES="${gpu_id}" python main_nerf_watermark.py \
        "${dataset_path}" \
        --workspace "outputs/${scene}_16bit_watermarked_${seed}" \
        -O \
        --bound 1.0 \
        --scale 0.8 \
        --dt_gamma 0 \
        --patch_size 2 \
        --seed "${seed}" \
        --scene "${scene}" \
        --test &
    pids+=("$!")
    running_scenes+=("${scene}")
done

for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "Finished ${running_scenes[$i]} with seed ${seed}"
    else
        echo "Failed ${running_scenes[$i]} with seed ${seed}" >&2
        failed=1
    fi
done

exit "${failed}"
