FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY enzymeforge/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && \
    pip install --no-cache-dir pytest && \
    rm /tmp/requirements.txt

# Copy entire project
COPY . /app

WORKDIR /app

# Default: run smoke tests
CMD ["pytest", "tests/test_smoke.py", "-v"]
