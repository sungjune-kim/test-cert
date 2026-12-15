CUDA_VISIBLE_DEVICES=6 python w_embedder_with_pose_with_GS_bit.py \
  --input_data_path data/nerf_synthetic/chair \
  --output_data_path data/nerf_synthetic/watermark_tifs/chair/chair_16bit_watermarked \
  --min_f 70 --max_f 100 \
  --watermark_strength 0.1 \
  --watermark_bits 1011101001101001


CUDA_VISIBLE_DEVICES=6 python w_embedder_with_pose_with_GS_bit.py \
  --input_data_path data/nerf_synthetic/ficus \
  --output_data_path data/nerf_synthetic/watermark_tifs/ficus/ficus_16bit_watermarked \
  --min_f 70 --max_f 100 \
  --watermark_strength 0.1 \
  --watermark_bits 1011101001101001


CUDA_VISIBLE_DEVICES=6 python w_embedder_with_pose_with_GS_bit.py \
  --input_data_path data/nerf_synthetic/hotdog \
  --output_data_path data/nerf_synthetic/watermark_tifs/hotdog/hotdog_16bit_watermarked \
  --min_f 70 --max_f 100 \
  --watermark_strength 0.1 \
  --watermark_bits 1011101001101001


CUDA_VISIBLE_DEVICES=6 python w_embedder_with_pose_with_GS_bit.py \
  --input_data_path data/nerf_synthetic/lego \
  --output_data_path data/nerf_synthetic/watermark_tifs/lego/lego_16bit_watermarked \
  --min_f 70 --max_f 100 \
  --watermark_strength 0.1 \
  --watermark_bits 1011101001101001


CUDA_VISIBLE_DEVICES=6 python w_embedder_with_pose_with_GS_bit.py \
  --input_data_path data/nerf_synthetic/materials \
  --output_data_path data/nerf_synthetic/watermark_tifs/materials/materials_16bit_watermarked \
  --min_f 70 --max_f 100 \
  --watermark_strength 0.1 \
  --watermark_bits 1011101001101001


CUDA_VISIBLE_DEVICES=6 python w_embedder_with_pose_with_GS_bit.py \
  --input_data_path data/nerf_synthetic/mic \
  --output_data_path data/nerf_synthetic/watermark_tifs/mic/mic_16bit_watermarked \
  --min_f 70 --max_f 100 \
  --watermark_strength 0.1 \
  --watermark_bits 1011101001101001
