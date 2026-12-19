# Watermark Certification Test

The **[생성형 AI 저작권 글로벌 인재양성]** certification experiment trains NeRF models on six scenes with a 16-bit watermark and evaluates rendering quality and watermark recovery across three seeds.

Run all commands from the cloned directory in Bash. Training and evaluation use the same Docker image.

## 1. Download the dataset

You need access to the kuaicv NAS, `wget`, and `unzip`. If the watermarked dataset is already in place, skip the download. If not, simply run:

```bash
bash download_data.sh
```

Check that the extracted dataset includes all six **pre-watermarked** scenes. The runner uses these images directly and skips rendering.

```text
test-cert/
└── data/
    └── nerf_synthetic/
        └── watermark_tifs/
            ├── chair/chair_16bit_watermarked/
            ├── ficus/ficus_16bit_watermarked/
            ├── hotdog/hotdog_16bit_watermarked/
            ├── lego/lego_16bit_watermarked/
            ├── materials/materials_16bit_watermarked/
            └── mic/mic_16bit_watermarked/
```

Each scene directory should contain the `train/`, `val/`, and `test/` images and their corresponding `transforms_*.json` files. The dataset must be writable because evaluation copies `transforms_test.json` to `transforms_test_watermark.json`.

## 2. Build the Docker image

Use a Linux host with an NVIDIA GPU, a compatible driver, Docker, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The [Dockerfile](./Dockerfile) installs PyTorch and builds the CUDA extensions.

```bash
sudo docker build --network=host -t test-cert:cu121 .
```

## 3. Train and Evaluate

Choose the GPU with `GPU_ID`. For example, to use GPU 0, run

```bash
GPU_ID=0 bash docker_run.sh
```

[`docker_run.sh`](./docker_run.sh) defaults to GPU **0** and the watermarked bit. If your dataset uses a different watermark, pass the matching 16 binary digits alongside `GPU_ID`.

The launcher mounts the dataset, `outputs/`, and [run.sh](./run.sh) into the container. All six scenes run concurrently on the selected GPU, so it needs enough memory for six processes(~20G). Each phase (train/eval) waits for all six jobs to finish.

## 4. Summarize results

Run the summary separately after evaluation. [summarize_results.py](./summarize_results.py) reads the last reported PSNR, LPIPS, SSIM, and BitAcc from each `log_ngp.txt` and averages each metric across the scenes with available values.

```
python summarize_results.py --seeds 0
```
Example output:

```text
========================================================================
SEED: 0
========================================================================
Scene        | PSNR         | LPIPS        | SSIM         | BitAcc
-------------+--------------+--------------+--------------+-------------
chair        | 34.7112      | 0.0128       | 0.9821       | 0.9694
ficus        | 33.4055      | 0.0168       | 0.9799       | 0.9759
hotdog       | 36.5680      | 0.0208       | 0.9782       | 0.9628
lego         | 35.2045      | 0.0101       | 0.9784       | 0.9575
materials    | 29.0175      | 0.0400       | 0.9419       | 0.9672
mic          | 35.7890      | 0.0091       | 0.9888       | 0.9584
-------------+--------------+--------------+--------------+-------------
AVERAGE      | 34.1159      | 0.0183       | 0.9749       | 0.9652
```

Built on [torch-ngp](https://github.com/ashawkey/torch-ngp) and [MantleMark](https://github.com/luo-ziyuan/MantleMark). See [LICENSE](./LICENSE).
