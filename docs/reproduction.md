# Rebuilding the Sim XR RC10 simulation policy

## Download the Docker archive

The [RC10 Docker archive](https://github.com/filmxr/simxr-physical-ai-competition-2026/releases/tag/rc10-linux-amd64) includes the controller, DROID checkpoint and encoders. Read the [FLUX Kommunity License](https://github.com/filmxr/simxr-physical-ai-competition-2026/blob/696d15e/build/LICENSE.md) and [notices](https://github.com/filmxr/simxr-physical-ai-competition-2026/blob/696d15e/THIRD_PARTY_NOTICES.md) before downloading. This package is for non-commercial simulation research and evaluation.

Run in an empty directory on Linux amd64 with Bash, curl, GNU coreutils and Docker. GitHub hosts the 21,950,208,000-byte tar in 11 parts. The script verifies each part and the assembled archive. Rerun it to resume at the last complete part. Allow about 75 GB of free space for download, loading and preparation.

```sh
curl -fL https://github.com/filmxr/simxr-physical-ai-competition-2026/releases/download/rc10-linux-amd64/download-rc10.sh -o download-rc10.sh
bash download-rc10.sh &&
  docker load -i sim-xr-rc10-linux-amd64.tar &&
  test "$(docker image inspect -f '{{.Id}}' sim-xr-rc10:public-load)" = 'sha256:f867656475a4b40beeb4305175ec4d2133b8c02843e79afdc05549dfddc0e25d'
```

Archive SHA-256 `fd3a870fa02739c6099cde260ea6dc5dffe83452cf6fa6982b0d5d111cfd2023` · [SHA256SUMS](https://github.com/filmxr/simxr-physical-ai-competition-2026/releases/download/rc10-linux-amd64/SHA256SUMS) · [Part checksums](https://github.com/filmxr/simxr-physical-ai-competition-2026/releases/download/rc10-linux-amd64/PARTS.sha256)

**First start requires internet access.** The launcher fetches 18 GPU packages directly from PyPI and verifies the hashes from the FLUX Action lockfile. Review the [NVIDIA terms](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html) before installation. No Hugging Face login is needed.

To prepare for offline use, run this once with network access using the local Docker builder. This installs dependencies without starting inference.

```sh
docker build --pull=false -t sim-xr-rc10:offline - <<'EOF'
FROM sim-xr-rc10:public-load
RUN /opt/rc10-launch --prepare-only
EOF
```

Keep the prepared image local. Use `bash build/check_gpu.sh sim-xr-rc10:offline` from the source checkout for the offline check on an NVIDIA GPU with NVIDIA Container Toolkit. Without this preparation, each fresh container downloads the packages on first launch.

The archive comes from `sim-xr-rc10:source` (image ID `sha256:12f15b05bd72706c34e871ff09756100a18ba122f3d50567b8e0146ce71daf9f`). We removed Git metadata, the build cache and GPU packages from the dependency layer and added a launcher. The public image ID identifies its Docker configuration. The scored submission used a different registry manifest. We checked the public package with `docker load`, the controller and weight checksums, and dependency installation. The GPU and episode results below apply to the source rebuild only.

For the commands below, substitute `sim-xr-rc10:offline` wherever the GPU or scoring example uses `sim-xr-rc10:source`. The source build is optional.

## Rebuild from source

To reproduce [scored RC10 submission `676bbeae44b93346`](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=676bbeae44b93346), build the image from [commit `696d15ecb76b7455ccc3e4c3b333cf43d24f957a`](https://github.com/filmxr/simxr-physical-ai-competition-2026/commit/696d15ecb76b7455ccc3e4c3b333cf43d24f957a) using the root Dockerfile.

The scored image’s registry manifest digest was `sha256:eac289a709b0fb109e63a1bdb253777a4984289d490cc4c23aa030efb2f709ca`. A rebuild may yield a different digest. The original image config was `sha256:b9e36dd5d287e7d6070eefc9b78eeff0f9b0b7da93cb361e44d2ab033878213f`. The submission ran offline on Linux amd64.

In a fresh clone, check out the exact revision before running the verification and build commands below.

```sh
git checkout --detach 696d15ecb76b7455ccc3e4c3b333cf43d24f957a
```

## Verify the code without a GPU

Run `python3 build/verify.py` from the repository root. It checks all 602 controller files against the merged filesystem recovered from RC10. The runtime directory contains 82 inherited files. The rc10 directory preserves the 520 files from the last Docker layer, including its historical Dockerfile. Build with the **root** Dockerfile.

For a functional routing check, use a fresh Python 3.12 environment.

```sh
python3 -m pip install -r requirements.txt scipy==1.15.3
python3 build/test_router.py
```

This overlays the two controller directories in a temporary directory. It checks that scene 295 produces six finite eight-component commands with either shoulder camera order. An unknown prompt must reach a stub for FLUX. The test uses stored reference images and does not measure task completion.

## Prepare the policy

Read the [model license](../build/LICENSE.md) and [notices](../THIRD_PARTY_NOTICES.md). Use the Hugging Face Hub CLI in a clean virtual environment. Obtain access to the [base encoders](https://huggingface.co/black-forest-labs/flux-3-action-base) and authenticate with `hf auth login` outside the repository. The commands below stage about 18.5 GB of model files. Allow additional disk space for Docker layers and the build context. Never put tokens in the build context.

```sh
python3 -m pip install huggingface_hub
hf download simxrtech/flux-3-action-droid-molmospaces-pick-place-200 --revision 84592f175512feac3604ccaa35ea29fbae43cc71 --local-dir checkpoint
hf download black-forest-labs/flux-3-action-base --revision 62878e2925e59b7a89ec14463ce89932624c490d --include 'text_encoder/*' 'video_vae.safetensors' --local-dir encoders
sha256sum -c build/encoders.sha256
python3 build/verify.py
docker build --platform linux/amd64 -t sim-xr-rc10:source .
```

The build fetches a pinned FLUX Action commit and copies the staged model files into the image. Our Linux amd64 build used the standard Docker cache with `DOCKER_BUILDKIT=0` and produced `sim-xr-rc10:source` (local image ID `12f15b05bd72`). We downloaded the public Sim XR checkpoint and staged the base encoders from a local Hugging Face cache. Hash checks passed for all 602 controller files, the three encoder weight files, `model.safetensors` and `config.json`.

## Check the offline server

On Linux with NVIDIA Container Toolkit, run the following command. Set `DOCKER_SUDO=1` if Docker requires non-interactive sudo.

```sh
bash build/check_gpu.sh sim-xr-rc10:source
```

The script runs the policy with `--network none`. On an NVIDIA L40S, both WebSocket sessions over container loopback passed the checkpoint and camera mapping checks. With static observations, the candle controller returned a finite 6 × 8 action array and the FLUX fallback returned a finite 32 × 8 array.

## Score one simulation episode

Use a working [MolmoSpaces](https://github.com/allenai/molmospaces/tree/67acef9a17bb8212a18aadfc8f62ff6171d84891) installation with its benchmark assets and [Positronic simulator](https://github.com/Positronic-Robotics/positronic/tree/52720c70930245c5b4c68529d1cb8f2031aa1912/positronic/simulator). The simulator runs on the host. Point the variables below at your installation. The policy stays offline and receives only the instruction, three images, joint positions and gripper state.

```sh
export MOLMO_PYTHON=/path/to/molmospaces/.venv/bin/python
export MLSPACES_ASSETS_DIR=/path/to/molmospaces/assets
export MLSPACES_CACHE_DIR=/path/to/molmospaces/cache
SIM=/path/to/positronic/simulator
export PYTHONPATH="$SIM/env_server:$SIM/molmo_spaces"
export MUJOCO_GL=egl
bash build/check_gpu.sh sim-xr-rc10:source --score
```

The [client](../build/score_candle.py) resets FrankaPickHardBench episode 295, “pick up the cream candle.” It uses a 20-second horizon, a 66 ms simulator step, 15 Hz commands and a two-step response delay. The simulator supplies the terminal success flag under `strict_v1`. Exit code 2 means no terminal success or at least one arm refusal. This known scene is part of the controller references. It does not test generalization or reproduce the competition leaderboard.

**Local result.** The same offline image completed episode 295 with `done=true` and `success=true` after 158 steps, 7 policy requests and 0 arm refusals. MolmoSpaces warned that Objaverse data `20260131` is newer than the benchmark version `20251016_from_20250610` and may contain different assets. This run did not re-evaluate the 86.79% public score.

The red mug training comparison used a separate experimental fine-tune and held-out starting positions. This release covers the submitted hybrid policy. The CPU camera example only detects the marker.
