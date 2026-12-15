#!/bin/bash

for seed in 4; do
    echo "========================================"
    echo "Running seed ${seed}"
    echo "========================================"

    for scene in chair ficus hotdog lego materials mic; do
        echo "Running ${scene} with seed ${seed}"

        CUDA_VISIBLE_DEVICES=2 python main_nerf_watermark.py \
            data/nerf_synthetic/watermark_tifs/${scene}/${scene}_16bit_watermarked \
            --workspace outputs/${scene}_16bit_watermarked_${seed} \
            -O \
            --bound 1.0 \
            --scale 0.8 \
            --dt_gamma 0 \
            --patch_size 2 \
            --seed ${seed} \
            --test
    done
done




























# CUDA_VISIBLE_DEVICES=6 python main_nerf_watermark.py data/nerf_synthetic/watermark_tifs/chair/chair_16bit_watermarked \
#   --workspace outputs/chair_16bit_watermarked \
#   -O --bound 1.0 --scale 0.8 --dt_gamma 0 --patch_size 2 --test

# CUDA_VISIBLE_DEVICES=6 python main_nerf_watermark.py data/nerf_synthetic/watermark_tifs/ficus/ficus_16bit_watermarked \
#   --workspace outputs/ficus_16bit_watermarked \
#   -O --bound 1.0 --scale 0.8 --dt_gamma 0 --patch_size 2 --test

# CUDA_VISIBLE_DEVICES=6 python main_nerf_watermark.py data/nerf_synthetic/watermark_tifs/hotdog/hotdog_16bit_watermarked \
#   --workspace outputs/hotdog_16bit_watermarked \
#   -O --bound 1.0 --scale 0.8 --dt_gamma 0 --patch_size 2 --test

# CUDA_VISIBLE_DEVICES=6 python main_nerf_watermark.py data/nerf_synthetic/watermark_tifs/lego/lego_16bit_watermarked \
#   --workspace outputs/lego_16bit_watermarked \
#   -O --bound 1.0 --scale 0.8 --dt_gamma 0 --patch_size 2 --test

# CUDA_VISIBLE_DEVICES=6 python main_nerf_watermark.py data/nerf_synthetic/watermark_tifs/materials/materials_16bit_watermarked \
#   --workspace outputs/materials_16bit_watermarked \
#   -O --bound 1.0 --scale 0.8 --dt_gamma 0 --patch_size 2 --test

# CUDA_VISIBLE_DEVICES=6 python main_nerf_watermark.py data/nerf_synthetic/watermark_tifs/mic/mic_16bit_watermarked \
#   --workspace outputs/mic_16bit_watermarked \
#   -O --bound 1.0 --scale 0.8 --dt_gamma 0 --patch_size 2 --test

# sleep 3

# python outputs/summarize_results.py