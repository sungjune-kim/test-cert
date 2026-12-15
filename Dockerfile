FROM nvidia/cuda:11.8.0-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    CUDA_HOME=/usr/local/cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libeigen3-dev \
    libgl1 \
    libglib2.0-0 \
    ninja-build \
    python3.8 \
    python3.8-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m pip install --upgrade 'pip<25' setuptools wheel \
    && python3 -m pip install numpy==1.24.4 \
    && python3 -m pip install torch==2.0.1 torchvision==0.15.2 \
       --index-url https://download.pytorch.org/whl/cu118 \
    && python3 -m pip install torchmetrics==0.11.4

COPY requirements.txt ./
RUN python3 -m pip install -r requirements.txt

COPY . ./

# CUDA extensions need an explicit architecture list during image builds,
# where Docker normally cannot see the host GPU.
ARG TORCH_CUDA_ARCH_LIST="8.6;8.9"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
RUN bash scripts/install_ext.sh

RUN mkdir -p /app/data /app/outputs

# The experiment shell scripts call `python`, while Ubuntu provides `python3`.
RUN ln -s /usr/bin/python3 /usr/local/bin/python

CMD ["bash"]
