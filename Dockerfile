FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.11 \
        python3-pip \
        python3.11-venv \
        build-essential \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m pip install --no-cache-dir --upgrade pip setuptools wheel uv

WORKDIR /workspace

COPY pyproject.toml uv.lock README.md main.py ./
COPY transformers ./transformers

# Keep dependency resolution reproducible with the lock file.
RUN uv sync --frozen --no-dev

ENV PATH="/workspace/.venv/bin:${PATH}"
ENV TOKENIZERS_PARALLELISM=false

CMD ["bash"]