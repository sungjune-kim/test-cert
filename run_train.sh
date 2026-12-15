#!/bin/bash

seed=0

for scene in chair ficus hotdog lego materials mic; do
    echo "Running ${scene} with seed ${seed}"

    python main_nerf_watermark.py \
        data/nerf_synthetic/watermark_tifs/${scene}/${scene}_16bit_watermarked \
        --workspace outputs/${scene}_16bit_watermarked_${seed} \
        -O \
        --bound 1.0 \
        --scale 0.8 \
        --dt_gamma 0 \
        --patch_size 2 \
        --seed ${seed}
done


# for seed in {1..4}; do
#     echo "========================================"
#     echo "Running seed ${seed}"
#     echo "========================================"

#     for scene in chair ficus hotdog lego materials mic; do
#         echo "Running ${scene} with seed ${seed}"

#         CUDA_VISIBLE_DEVICES=5 python main_nerf_watermark.py \
#             data/nerf_synthetic/watermark_tifs/${scene}/${scene}_16bit_watermarked \
#             --workspace outputs/${scene}_16bit_watermarked_${seed} \
#             -O \
#             --bound 1.0 \
#             --scale 0.8 \
#             --dt_gamma 0 \
#             --patch_size 2 \
#             --seed ${seed}
#     done
# done
