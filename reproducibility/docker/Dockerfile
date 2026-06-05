FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3.10-venv python3-pip \
    git build-essential ninja-build ffmpeg libgl1 libglib2.0-0 \
    ca-certificates curl unzip \
 && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m pip install --upgrade pip setuptools wheel virtualenv

RUN python3.10 -m venv /opt/venvs/base \
 && /opt/venvs/base/bin/pip install --upgrade pip setuptools wheel \
 && /opt/venvs/base/bin/pip install numpy ensemble-boxes pillow tqdm opencv-python-headless

RUN python3.10 -m venv /opt/venvs/codetr \
 && /opt/venvs/codetr/bin/pip install --upgrade pip 'setuptools<81' wheel \
 && /opt/venvs/codetr/bin/pip install \
      torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
      --extra-index-url https://download.pytorch.org/whl/cu113 \
 && /opt/venvs/codetr/bin/pip install \
      mmcv-full==1.7.0 \
      -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.12/index.html \
 && /opt/venvs/codetr/bin/pip install \
      numpy==1.23.5 opencv-python-headless==4.7.0.72 pillow tqdm pycocotools scipy terminaltables

RUN git clone --depth 1 https://github.com/Sense-X/Co-DETR.git /opt/Co-DETR \
 && /opt/venvs/codetr/bin/pip install --no-build-isolation -v -e /opt/Co-DETR

ARG RFDETR_VERSION=1.7.1
ARG RFDETR_PRESERVE_TORCH=0
ARG RFDETR_TORCH_VERSION=2.6.0+cu118
ARG RFDETR_TORCHVISION_VERSION=0.21.0+cu118

RUN python3.10 -m venv /opt/venvs/rfdetr \
 && /opt/venvs/rfdetr/bin/pip install --upgrade pip setuptools wheel \
 && /opt/venvs/rfdetr/bin/pip install \
      torch==${RFDETR_TORCH_VERSION} torchvision==${RFDETR_TORCHVISION_VERSION} --index-url https://download.pytorch.org/whl/cu118 \
 && if [ "${RFDETR_PRESERVE_TORCH}" = "1" ]; then \
      printf 'torch==%s\ntorchvision==%s\n' "${RFDETR_TORCH_VERSION}" "${RFDETR_TORCHVISION_VERSION}" > /tmp/rfdetr_constraints.txt; \
      /opt/venvs/rfdetr/bin/pip install \
        --constraint /tmp/rfdetr_constraints.txt \
        --extra-index-url https://download.pytorch.org/whl/cu118 \
        rfdetr==${RFDETR_VERSION} pillow numpy tqdm opencv-python-headless python-dateutil; \
    else \
      /opt/venvs/rfdetr/bin/pip install rfdetr==${RFDETR_VERSION} pillow numpy tqdm opencv-python-headless python-dateutil; \
    fi \
 && /opt/venvs/rfdetr/bin/python -c "import importlib.metadata as md; pkgs=('rfdetr','torch','torchvision','numpy','transformers'); [print(f'{p}=={md.version(p)}') for p in pkgs]"

COPY reproducibility/scripts /opt/clearsar-repro/scripts
ENV PATH="/opt/clearsar-repro/scripts:/opt/venvs/base/bin:${PATH}" \
    CODETR_REPO=/opt/Co-DETR

WORKDIR /clearsar

ENTRYPOINT ["clearsar-repro"]
