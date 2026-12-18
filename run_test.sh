#!/bin/bash

seed=0

if (( $# == 0 )); then
    set -- chair ficus hotdog lego materials mic
fi

for scene in "$@"; do
    echo "Running ${scene} with seed ${seed}"

    dataset_path=data/nerf_synthetic/watermark_tifs/${scene}/${scene}_16bit_watermarked
    cp "${dataset_path}/transforms_test.json" "${dataset_path}/transforms_test_watermark.json"

    python main_nerf_watermark.py \
        "${dataset_path}" \
        --workspace outputs/${scene}_16bit_watermarked_${seed} \
        -O \
        --bound 1.0 \
        --scale 0.8 \
        --dt_gamma 0 \
        --patch_size 2 \
        --seed ${seed} \
        --scene ${scene} \
        --test
done
