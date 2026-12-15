#!/bin/bash

watermark_bits="${WATERMARK_BITS-1011101001101001}"
if [[ ! ${watermark_bits} =~ ^[01]{16}$ ]]; then
    echo "WATERMARK_BITS must contain exactly 16 binary digits." >&2
    exit 1
fi

for scene in chair ficus hotdog lego materials mic; do
    echo "Rendering ${scene} with watermark bits ${watermark_bits}"

    python w_embedder_with_pose_with_GS_bit.py \
      --input_data_path data/nerf_synthetic/${scene} \
      --output_data_path data/nerf_synthetic/watermark_tifs/${scene}/${scene}_16bit_watermarked \
      --min_f 70 --max_f 100 \
      --watermark_strength 0.1 \
      --watermark_bits "${watermark_bits}"
done
