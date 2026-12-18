# Sim XR · Physical AI Competition 2026

**#1 on the public simulation leaderboard on December 14, 2026** · **86.79%** · 182.25 of 210 points, including partial credit.

[Explore the interactive project page](https://simxrtech-physical-ai-competition-2026.static.hf.space/index.html) · [Hugging Face Space](https://huggingface.co/spaces/simxrtech/physical-ai-competition-2026)

[![Watch the Sim XR Physical AI Competition film on YouTube](docs/video.jpg)](https://youtu.be/qfldn28fgSk)

[Watch on YouTube · 4 min 30 sec](https://youtu.be/qfldn28fgSk) · [Read the illustrated technical write-up](docs/index.md) · [Competition leaderboard](https://competition.phail.ai/#leaderboard) · [Replay our submission](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=676bbeae44b93346)

[Compare six published approaches](docs/approaches.md) · [Two-page PDF with results and transfer hypotheses](docs/approaches.pdf)

We used Astra to write a camera-based Python controller to teach FLUX.3 Action to stand a red mug upright. We recorded 30 successful demonstrations and trained the model to imitate them. On the same 20 new simulated starts, the model succeeded twice. Its teacher succeeded 16 times.

We kept the teacher. Our offline system uses the instruction and camera views to choose a specialist or FLUX. If a specialist stalls, FLUX can take over. The language model helped us write code during development.

![How a camera-based controller hands control back to FLUX](docs/router.jpg)

## Try the wrist camera example

The example uses a frame from a local RoboLab simulation. It runs the red mask and base-marker detection from [the submitted controller layer](rc10/mug_router.py) on a CPU. It looks for a light disc surrounded by red and rejects ambiguous detections. The output is a pixel coordinate. Scoring a full grasp requires a simulator rollout.

With Python 3.12, run these commands from the repository root in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python examples/mug_vision.py
```

Expected marker center in the included 1280 × 720 frame, measured from the top left, is **(673.84, 491.17)** pixels.

## Inspect the results

Run `python results/scores.py` to sum [the reported subset points](results/public.csv). The public comparison covers two simulators. Each contributed 105 points.

| Entry | Points | Public score |
| --- | ---: | ---: |
| [Fine-tuned FLUX](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=3678d33678561) | 122.37 | 58.27% |
| [RC10](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=676bbeae44b93346) | 182.25 | 86.79% |

The [local mug comparison](results/mug.csv) uses separate test starts. Empty cells indicate unreported comparisons. The hardware finale and hidden tasks are separate stages of the competition.

## Download RC10 for Docker

[Linux amd64 release](https://github.com/filmxr/simxr-physical-ai-competition-2026/releases/tag/rc10-linux-amd64) · [Download script](https://github.com/filmxr/simxr-physical-ai-competition-2026/releases/download/rc10-linux-amd64/download-rc10.sh) · [Checksums](https://github.com/filmxr/simxr-physical-ai-competition-2026/releases/download/rc10-linux-amd64/SHA256SUMS)

This public package includes the controller, DROID checkpoint and encoders. It repackages the source rebuild and has a different image ID from the scored submission. Read the [FLUX license](build/LICENSE.md) and [notices](THIRD_PARTY_NOTICES.md) before downloading.

```sh
curl -fL https://github.com/filmxr/simxr-physical-ai-competition-2026/releases/download/rc10-linux-amd64/download-rc10.sh -o download-rc10.sh
bash download-rc10.sh && docker load -i sim-xr-rc10-linux-amd64.tar
```

The script verifies and joins 11 parts into one 21.95 GB archive. SHA-256 `fd3a870fa02739c6099cde260ea6dc5dffe83452cf6fa6982b0d5d111cfd2023`.

The loaded tag is `sim-xr-rc10:public-load`. Its first start downloads pinned GPU dependencies from PyPI. [Verify the image ID and prepare once for offline use](docs/reproduction.md#download-the-docker-archive).

## Reproduction status

To reproduce [scored RC10 submission `676bbeae44b93346`](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=676bbeae44b93346), build the image from [commit `696d15ecb76b7455ccc3e4c3b333cf43d24f957a`](https://github.com/filmxr/simxr-physical-ai-competition-2026/commit/696d15ecb76b7455ccc3e4c3b333cf43d24f957a) using the root Dockerfile.

The scored image’s registry manifest digest was `sha256:eac289a709b0fb109e63a1bdb253777a4984289d490cc4c23aa030efb2f709ca`. A rebuild may yield a different digest.

The [rebuild guide](docs/reproduction.md) explains how to verify the 602 controller files, download the [Sim XR FLUX checkpoint](https://huggingface.co/simxrtech/flux-3-action-droid-molmospaces-pick-place-200) and build with the [root Dockerfile](Dockerfile). Start with [routing logic](rc10/standard_router.py), the [mug controller](rc10/mug_router.py) and [camera calibration](runtime/mug/vision.py).

We built `sim-xr-rc10:source` from the root Dockerfile using the standard Docker cache. On an NVIDIA L40S, the policy passed both offline inference checks and completed known candle episode 295 under `strict_v1` in 158 steps with zero arm refusals. MolmoSpaces warned that Objaverse data `20260131` is newer than the benchmark assets. We did not re-evaluate the 86.79% leaderboard score.

## License

Our controller code is available under [Apache 2.0](LICENSE). The fine-tuned model has a [separate license](build/LICENSE.md). See [third-party notices](THIRD_PARTY_NOTICES.md).

## Authors

Georgy Molodtsov, Mikhail Kats and Mikhail Mokrushin · Sim XR

The robot evaluations in this work ran on the Positronic Robotics platform (https://positronic.ro).
