# Licensing and provenance

The original Sim XR controller and release code is distributed under the [Apache License 2.0](LICENSE). The license grant covers our code. Competition recordings, images, trademarks and third-party material retain their respective rights.

The serving and packaging files under build/third_party come from [Positronic Robotics](https://github.com/Positronic-Robotics/positronic) and are covered by Apache-2.0. We recovered these copies from the evaluated container. Sim XR adapted the serving integration for offline inference, including CUDA warm-up in flux3_serving/native.py. The project metadata in the image reports version 0.4.11. The Docker build retrieves [FLUX Action source](https://github.com/black-forest-labs/flux-action) under its upstream license. Other dependencies retain their respective licenses.

The [fine-tuned DROID model](https://huggingface.co/simxrtech/flux-3-action-droid-molmospaces-pick-place-200) and the video VAE are subject to the [FLUX Kommunity License](build/LICENSE.md). See the [attribution and modification notice](build/NOTICE). The text encoder supplied in the FLUX 3 Action Base repository is Qwen3-VL-4B-Instruct under Apache-2.0. No model weights are committed to this Git repository.

The robot evaluations in this work ran on the Positronic Robotics platform (https://positronic.ro).
