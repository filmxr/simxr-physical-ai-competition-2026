# Rebuilding the Sim XR RC10 simulation policy

The [submission](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=676bbeae44b93346) ran offline on Linux amd64. Its registry manifest digest was `sha256:eac289a709b0fb109e63a1bdb253777a4984289d490cc4c23aa030efb2f709ca`. The original image config was `sha256:b9e36dd5d287e7d6070eefc9b78eeff0f9b0b7da93cb361e44d2ab033878213f`. These identify the evaluated artifact. This source reconstruction can produce a different image digest.

## Verify the code without a GPU

Run `python3 build/verify.py` from the repository root. It checks all 602 controller files against the merged filesystem recovered from RC10. The runtime directory contains 82 inherited files. The rc10 directory preserves the 520 files from the last Docker layer, including its historical Dockerfile. Build with the **root** Dockerfile.

The Python package pins in requirements.txt cover only the wrist camera example. The container uses its own dependencies.

## Prepare the policy

Read the [model license](../build/LICENSE.md) and [notices](../THIRD_PARTY_NOTICES.md). Use the Hugging Face Hub CLI in a clean virtual environment. The base encoder files need network access during the build. If access requires authentication, pass a Hugging Face read token via the BuildKit secret hf_token. Never put tokens in the build context.

```sh
python3 -m pip install huggingface_hub
hf download simxrtech/flux-3-action-droid-molmospaces-pick-place-200 --local-dir checkpoint
python3 build/verify.py
docker build --platform linux/amd64 -t sim-xr-rc10 .
```

The build checks the policy and configuration hashes. It retrieves the upstream FLUX Action code and shared encoders at pinned revisions. We have verified the exported policy files and controller hashes. A fresh end-to-end Docker build, GPU inference and independent score reproduction remain unverified.

## Test in simulation

On a Linux host with the NVIDIA container runtime, check whether the server initializes offline.

```sh
docker run --rm --gpus all --network none sim-xr-rc10
```

This starts a policy server on port 8000 inside the container. Stop it after initialization. For an evaluation, run the server and a compatible [Positronic](https://github.com/Positronic-Robotics/positronic) simulation client on the same isolated network. Provide wrist and two exterior camera views, robot state and the instruction. Record the task, initial state, selected controller, any fallback, terminal score and errors for every episode. A successful startup alone does not reproduce the competition score. The competition's hidden scenes and grading service are separate.

The red mug training comparison used a separate experimental fine-tune and held-out starting positions. This release covers the submitted hybrid policy. The CPU camera example only detects the marker.
