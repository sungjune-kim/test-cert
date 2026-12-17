# Watermark Certification Test

Code for the **[생성형 AI 저작권 글로벌 인재양성]** certification experiment. This directory creates 16-bit-watermarked Blender-style NeRF images, trains NeRF models on them, and evaluates watermark recovery and rendering quality.

## Requirements

- Linux, a CUDA-capable GPU, and a working CUDA/PyTorch toolchain for the custom extensions.
- Conda and Python 3.8.

From this directory, set up the environment and build the extensions:

```bash
conda create -n test-cert python=3.8 -y
conda activate test-cert
pip install -r requirements.txt
bash scripts/install_ext.sh
```

## Dataset

Download `nerf_synthetic.zip` from the [original NeRF authors' dataset folder](https://drive.google.com/drive/folders/1cK3UDIJqKAAm7zyrxRYVFJ0BRMgrwhh4). Or for users with access to kuaicv NAS, download the data by runnning:
```bash
wget https://kuaicv.synology.me/datasets/watermark-cert/outputs.zip
```
For the certification test, we use 6 scenes: `chair`, `ficus`, `hotdog`, `lego`, `materials`, `mic`  Extract it under `./data` so the directory structure is:

```text
test-cert/
└── data/
    └── nerf_synthetic/
        ├── chair/
        ├── ficus/
        ├── hotdog/
        ├── lego/
        ├── materials/
        └── mic/
```

Each scene should contain `transforms_train.json`, `transforms_val.json`, `transforms_test.json`, and the referenced images. The dataset and model checkpoints are not included in this repository.

## Three-step workflow

Run these commands in order from `test-cert/`. Set `WATERMARK_BITS` once to any string of exactly 16 binary digits, then keep the same value for rendering, training, and evaluation:

```bash
export WATERMARK_BITS=1011101001101001
```

This is the default watermark bit if the variable is unset. 

**IMPORTANT:** All three stages should run with the same bit value. Since the scripts use fixed dataset and workspace paths, update those paths for a separate experiment so training does not resume an old checkpoint.

### 1. Rendering

Render and save bit-watermarked images under `./data/nerf_synthetic/watermark_tifs/`:

```bash
CUDA_VISIBLE_DEVICES=0 bash run_render.sh
```

### 2. Training

Train a NeRF on each watermarked dataset. Checkpoints and logs are saved under `./outputs/`:

```bash
CUDA_VISIBLE_DEVICES=0 bash run_train.sh
```

### 3. Evaluation

Test the trained checkpoints and measure Bit accuracy, PSNR, SSIM, and LPIPS. Results for each scene appear in `./outputs/<scene>_16bit_watermarked_0/log_ngp.txt`:

```bash
CUDA_VISIBLE_DEVICES=0 bash run_test.sh
```

After evaluation finishes for all six scenes, summarize their PSNR, LPIPS, SSIM, and BitAcc results (including the average across scenes):

```bash
python summarize_results.py
```


Example summary (values vary by run):

```text
========================================================================
SEED 0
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

## Docker Evaluation

Install Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). You need **already-watermarked** scene data at `nerf_synthetic/watermark_tifs/<scene>/<scene>_16bit_watermarked/` and checkpoints at `outputs/<scene>_16bit_watermarked_0/checkpoints/ngp_ep*.pth`. The watermark must match the one used to create those checkpoints.

Build the image from this directory:

```bash
sudo docker build --network=host -t test-cert:cu121 .
```

The `sudo` and `--network=host` options are needed on this host because the user lacks Docker socket access and the daemon has no default bridge network. On a host without those restrictions, `docker build -t test-cert:cu121 .` is sufficient.

Set the first two lines of [docker_eval.sh](./docker_eval.sh) to your existing dataset and output directories. Keep `realpath` if you use the `$(...)` form:

```bash
DATASET_DIR="$(realpath /actual/path/to/nerf_synthetic)"
OUTPUT_DIR="$(realpath /actual/path/to/outputs)"
```

`realpath` follows symbolic links and returns an absolute path; the target must exist. You may instead assign an absolute path directly without `$(realpath ...)`. The dataset and output mounts are writable because evaluation creates a test-transform copy and writes logs and renders.

Run evaluation and print the summary:

```bash
bash docker_eval.sh {scene_name}
```

The [Dockerfile](./Dockerfile) builds the CUDA extensions into the image; [docker_eval.sh](./docker_eval.sh) mounts your data and checkpoints, runs the test, then calls the summarizer.

Built on [torch-ngp](https://github.com/ashawkey/torch-ngp) and [MantleMark](https://github.com/luo-ziyuan/MantleMark). See [LICENSE](./LICENSE).
