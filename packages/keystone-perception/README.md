# keystone-perception

Stateless single-event visual perception for security cameras, extracted from
[Keystone](https://github.com/seeARMS/keystone). Licensed under Apache-2.0.

It aligns frames, picks time-aligned detail crops, rejects translucent
reflections, prompts a vision-language model and grounds its answer (vehicle
makes, wildlife species), and returns one canonical `PerceptionResult`.

The core needs only Pillow, NumPy and aiohttp. Heavy models plug in through
adapters (`ObjectDetector`, `MultimodalEmbedder`, `VisionTransport`). The
`[onnx]` extra adds ONNX Runtime and registers YOLOX and int8 CLIP loaders, so
`PERCEPTION_MODEL_DIR` enables the `yolox` detector and `clip` embedder without
installing the Keystone application:

```sh
pip install 'keystone-perception[onnx]'
PERCEPTION_MODEL_DIR=/path/to/models python -m keystone_perception.server --port 8799
```

```python
from keystone_perception import FrameInput, PerceptionRequest, VisionConfig, analyze_event
from keystone_perception.vlm import VisionClient

client = VisionClient(VisionConfig(provider="ollama", model="qwen3.5:9b"))
result = await analyze_event(
    PerceptionRequest(frames=(FrameInput(id="f1", timestamp_ms=0, image_bytes=jpeg),)),
    vision_client=client,
)
print(result.to_dict())
```

Hosted VLMs include Gemini (`provider="gemini"`) and Cloudflare Workers AI
(`provider="workers-ai"`); `keystone_perception.cloud_adapters` adds Workers AI DETR
detection and embeddings. To serve the engine over HTTP:

```sh
PERCEPTION_VLM_PROVIDER=workers-ai CLOUDFLARE_ACCOUNT_ID=<account> CLOUDFLARE_API_TOKEN=<token> \
  python -m keystone_perception.server --host 127.0.0.1 --port 8799
```

`POST /v1/analyze` takes a `PerceptionRequest` as JSON and returns a `PerceptionResult`;
`GET /healthz` lists the available detectors and embedders. See
`docker/Dockerfile.perception` for a container image.
