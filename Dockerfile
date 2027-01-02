# Container image for pileup-transformer: runs the test suite and the TrackML
# evaluation (inference with the trained model in models/). See "Running with
# Docker" in the README for a plain-language walk-through.
#
#   CPU image (default, works on any laptop, including Apple Silicon):
#     docker build -t pileup-tf:cpu .
#   GPU image (NVIDIA, Linux host with the NVIDIA Container Toolkit):
#     docker build -t pileup-tf:gpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 .

# 1. Base image: a small official Debian image with Python already installed.
FROM python:3.12-slim

# 2. Build arguments: knobs you can turn at build time with --build-arg.
#    TORCH_INDEX picks which PyTorch wheels pip downloads. The CPU wheels are
#    ~200 MB; the CUDA wheels are a few GB but bring their own CUDA libraries,
#    so the base image does not need CUDA installed.
ARG TORCH_VERSION=2.6.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

# 3. Environment: no .pyc files, unbuffered logs (prints appear immediately),
#    no pip cache kept inside the image, and a matplotlib cache folder that the
#    non-root user below can write to.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# 4. Dependencies first, code later. Docker caches every step (a "layer") and
#    only re-runs a step when its inputs change. Installing PyTorch takes
#    minutes; editing a .py file should not redo it. So this step only sees
#    pyproject.toml, and reads the dependency list from it (one source of truth).
COPY pyproject.toml ./
RUN pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}" \
 && python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; print('\n'.join(p['dependencies'] + p['optional-dependencies']['dev']))" > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt

# 5. Now the project itself. Changing code only re-runs the steps from here on.
COPY src/ src/
RUN pip install --no-deps .
COPY configs/ configs/
COPY models/ models/
COPY scripts/ scripts/
COPY tests/ tests/

# 6. Do not run as root: if something inside the container goes wrong, it
#    cannot touch more than it needs. uid 1000 matches the first user on most
#    Linux machines, so files written to mounted folders belong to you.
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/outputs /data \
 && chown app /app/outputs /data
USER app

# 7. What runs by default with `docker run pileup-tf:cpu`: the test suite.
#    Any other command can be given after the image name instead. (The pytest
#    cache is off because the code folder is read-only for the "app" user.)
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
