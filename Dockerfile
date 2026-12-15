FROM python:3.12-slim-trixie AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        mesa-va-drivers \
        ca-certificates \
        libcap2-bin \
        postgresql-client \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 keystone \
    && useradd --system --uid 10001 --gid keystone --home-dir /state --no-create-home --shell /usr/sbin/nologin keystone \
    && setcap 'cap_net_bind_service=+ep' "$(readlink -f "$(command -v python3)")"

WORKDIR /app
COPY pyproject.toml LICENSE NOTICE README.md ./
COPY src/ ./src/
COPY packages/keystone-perception/NOTICE ./packages/keystone-perception/
COPY packages/keystone-perception/src/ ./packages/keystone-perception/src/

RUN pip install --no-cache-dir ".[mqtt]" \
    && mkdir -p /state \
    && chown -R keystone:keystone /state

VOLUME ["/state"]
ENV KEYSTONE_STATE_DIR=/state

EXPOSE 443 8080 8088 10001/udp

USER keystone

ENTRYPOINT ["keystone"]
CMD ["run"]

FROM runtime AS cuda
USER root
# The CPU and GPU wheels install the same onnxruntime module.
RUN --mount=type=bind,source=docker/cuda-requirements.txt,target=/tmp/cuda-requirements.txt \
    --mount=type=cache,target=/root/.cache/pip \
    pip uninstall -y onnxruntime \
    && pip install --only-binary=:all: -r /tmp/cuda-requirements.txt \
    && find /usr/local/lib/python*/site-packages/nvidia -type d -name lib > /etc/ld.so.conf.d/keystone-cuda.conf \
    && ldconfig
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_VISIBLE_DEVICES=all
USER keystone

FROM runtime AS cuda12
USER root
# The CPU and GPU wheels install the same onnxruntime module.
RUN --mount=type=bind,source=docker/cuda12-requirements.txt,target=/tmp/cuda-requirements.txt \
    --mount=type=cache,target=/root/.cache/pip \
    pip uninstall -y onnxruntime \
    && pip install --only-binary=:all: -r /tmp/cuda-requirements.txt \
    && find /usr/local/lib/python*/site-packages/nvidia -type d -name lib > /etc/ld.so.conf.d/keystone-cuda.conf \
    && ldconfig
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_VISIBLE_DEVICES=all
USER keystone

FROM runtime AS intel
USER root
RUN --mount=type=bind,source=docker/install-intel.sh,target=/tmp/install-intel.sh \
    sh /tmp/install-intel.sh
USER keystone

# Keep the published multi-architecture image CPU-only.
FROM runtime AS cpu
