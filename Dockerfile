# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm
ENV UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600 HF_HOME=/opt/hf-home PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates git libturbojpeg0 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.6 /uv /usr/local/bin/uv
WORKDIR /opt/flux-action
RUN git clone https://github.com/black-forest-labs/flux-action.git . && git checkout aea7863fbbbda1e282fa7bde2054e290bf09b3f8 && uv sync --locked --no-dev --python 3.12 --extra encoders && uv pip install --python .venv/bin/python 'natten==0.21.6+torch2100cu128' -f https://whl.natten.org/
COPY build/third_party/positronic-packages/ /opt/positronic-packages/
RUN bash /opt/positronic-packages/install-model-server-deps.sh /opt/flux-action/.venv/bin/python && uv pip install --python .venv/bin/python --no-deps /opt/positronic-packages/wire /opt/positronic-packages/model_server && uv pip check --python .venv/bin/python && uv pip install --python .venv/bin/python --target /opt/astra-lab/vendor --no-deps scipy==1.15.3 opencv-python-headless==4.13.0.92 && rm -rf /root/.cache/uv
COPY build/third_party/positronic-vendors/ /opt/positronic-vendors/
COPY build/LICENSE.md build/NOTICE /opt/flux3_action/
COPY LICENSE THIRD_PARTY_NOTICES.md /opt/notices/
WORKDIR /opt/positronic-vendors
ENV PYTHONPATH=/opt/positronic-vendors FLUX_POLICY_REPO=/opt/phail-molmo20000
RUN --mount=type=secret,id=hf_token . /opt/flux-action/.venv/bin/activate && python -c "from huggingface_hub import snapshot_download; from pathlib import Path; p=Path('/run/secrets/hf_token'); snapshot_download('black-forest-labs/flux-3-action-base',revision='62878e2925e59b7a89ec14463ce89932624c490d',allow_patterns=['text_encoder/*','video_vae.safetensors','LICENSE*','NOTICE*'],token=p.read_text().strip() if p.exists() else None)"
COPY checkpoint/ /opt/phail-molmo20000/
RUN cd /opt/phail-molmo20000 && echo 'c97298c08d75052df5961e73ead9e559d9589683502c9d9803e43c07c3cb87bb  model.safetensors' | sha256sum -c - && echo '01b7cd31a9508f7d1cd64a7d03f47113f1229ddef8ba8d490ceda598d88a0d65  config.json' | sha256sum -c -
COPY runtime/ /opt/astra-lab/
COPY rc10/ /opt/astra-lab/
COPY build/controller.sha256 /opt/controller.sha256
RUN cd /opt/astra-lab && sha256sum --quiet -c /opt/controller.sha256 && chmod +x start-standard
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1 UV_NO_SYNC=1
EXPOSE 8000
ENTRYPOINT ["/opt/astra-lab/start-standard"]
CMD ["droid_3cam","--compile_dit=False","--offload_text_encoder=False"]
