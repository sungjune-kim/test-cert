ROOT_DIR="$(pwd)"

DATASET_DIR="${ROOT_DIR}/data/nerf_synthetic"
OUTPUT_DIR="${ROOT_DIR}/outputs"
export WATERMARK_BITS=1011101001101001  # use the bits used for training
echo $DATASET_DIR
echo $OUTPUT_DIR

sudo docker run --rm --gpus all --network=host --shm-size=8g \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e CUDA_VISIBLE_DEVICES=1 -e WATERMARK_BITS \
  -v "$DATASET_DIR:/app/data/nerf_synthetic" \
  -v "$OUTPUT_DIR:/app/outputs" \
  test-cert:cu121 \
  bash -lc 'bash run_train.sh && bash run_test.sh "$@" && python3 summarize_results.py "$@"' _ "$@"
