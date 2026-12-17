DATASET_DIR="$(realpath /mnt/hdd0/fsp2/test/nerf_synthetic)"
OUTPUT_DIR="$(realpath /home/sungjune/MantleMark_fsp/test-cert/outputs)"
export WATERMARK_BITS=1011101001101001  # use the bits used for training

sudo docker run --rm --gpus all --network=host --shm-size=8g \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e CUDA_VISIBLE_DEVICES=0 -e WATERMARK_BITS \
  -v "$DATASET_DIR:/app/data/nerf_synthetic" \
  -v "$OUTPUT_DIR:/app/outputs" \
  test-cert:cu121 \
  bash -lc 'bash run_test.sh "$@" && python3 summarize_results.py "$@"' _ "$@"
