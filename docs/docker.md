# Docker for this project, in plain language

This page explains what the [Dockerfile](../Dockerfile) and
[docker-compose.yml](../docker-compose.yml) do and why they are written that way.

## The three words to know
- **Image**: a frozen snapshot of a small Linux system with Python, PyTorch, the
  libraries and this code already installed. Built once from the `Dockerfile`.
- **Container**: a running copy of an image. It starts in about a second, does its
  job, and with `--rm` is thrown away afterwards. Nothing it does changes the image.
- **Volume (bind mount)**: a folder on your machine that the container can see. Data
  and results live there, so they survive after the container is gone and never
  bloat the image.

Why it matters for ML work: "it works on my machine" goes away. The exact same image
runs the tests on a laptop, on a GPU server, and in a CI pipeline, and a colleague
can reproduce a result with one command instead of a page of install steps.

## What the Dockerfile does, step by step
1. **`FROM python:3.12-slim`**: start from a small official image that already has Python.
   *Slim* drops compilers and docs we do not need, which keeps the image smaller.
2. **`ARG TORCH_INDEX`**: one Dockerfile, two flavours. By default pip fetches the CPU
   build of PyTorch. Passing the CUDA index at build time gives the GPU build instead.
   The CUDA wheels ship their own CUDA libraries, so no special NVIDIA base image is needed.
3. **`ENV ...`**: small hygiene settings: unbuffered output so logs appear live, no pip
   cache stored in the image.
4. **Dependencies before code.** Docker builds in *layers* and reuses a layer if its
   inputs did not change. Installing PyTorch takes minutes, so that step only sees
   `pyproject.toml`. Editing a `.py` file later rebuilds in seconds, because only the
   steps after `COPY src/` run again. The dependency list is read from
   `pyproject.toml` so it is written in one place only.
5. **Copy the code, configs, trained model and tests.** The `.dockerignore` file keeps
   `.git`, data, outputs, docs and notebooks out, so the image holds only what runs.
6. **Run as a normal user, not root.** A basic security habit: a process in the
   container cannot change more than it needs to.
7. **`CMD`**: the default command (the test suite). Any other command can replace it,
   for example `docker run --rm pileup-tf:cpu python scripts/trackml_eval.py --help`.

## What docker compose adds
`docker compose` turns long `docker build` / `docker run` commands into short named
ones. Each *service* in `docker-compose.yml` is the same image with a different command
and the folders it needs:

| Command | What it runs |
|---|---|
| `docker compose run --rm test` | the pytest suite (40 tests) |
| `docker compose run --rm fetch-data` | downloads 100 open TrackML events into `./data` |
| `docker compose run --rm eval` | the trained model on the 15 held-out test events, on CPU |
| `docker compose --profile gpu run --rm eval-gpu` | the same on an NVIDIA GPU, fp16 |

The GPU service sits in a *profile*, so it only exists when asked for and never
breaks things on a laptop without a GPU.

## GPU in one paragraph
A container does not see the GPU by default. On a Linux machine with an NVIDIA driver,
the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
passes the GPU through; `docker run --gpus all ...` or the `deploy.resources` block in
the compose file asks for it. The driver stays on the host, the CUDA libraries come
inside the image. Quick check:
`docker compose --profile gpu run --rm eval-gpu python -c "import torch; print(torch.cuda.is_available())"`.
Docker on a Mac cannot use the Mac GPU, so there the CPU image is the one to use
(it runs natively on Apple Silicon).

## Useful everyday commands
```bash
docker images                       # images on this machine and their size
docker compose build --no-cache     # rebuild from scratch (e.g. to pick up new library versions)
docker compose run --rm test bash   # open a shell inside the container to look around
docker system prune                 # delete stopped containers and unused images
```

## Talking about it in an interview
- "I containerised my PyTorch project so the tests and the model evaluation run with
  one command on any machine, CPU or GPU, from the same Dockerfile."
- "I ordered the layers so dependencies are cached and code changes rebuild in seconds."
- "Data and results are mounted as volumes, not baked into the image, so the image
  stays small and the same image works with any dataset."
- "The GPU build is a build argument: the CUDA wheels bring their own runtime, so the
  host only needs the NVIDIA driver and Container Toolkit."
- "It runs as a non-root user, and `.dockerignore` keeps the git history and data out."

Natural next steps, if asked: a lock file with exact library versions for fully
reproducible builds; a multi-stage build to shrink the image; a CI job that builds the
image, runs the tests in it and pushes it to a registry; serving the model behind a
small HTTP API (for example FastAPI) in the same image.
