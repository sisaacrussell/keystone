from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from tokenizers import Tokenizer

from keystone import embedder
from keystone.config import EmbeddingsConfig, load_config
from keystone.embedder import ClipOnnxEmbedder, OllamaTextEmbedder, create_embedder
from keystone.ort_runtime import CUDA_EP
from keystone.ram_tags import RamTagVocabulary
from keystone.semantic_search import SemanticTagIndex


def test_clip_profile_config_defaults_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
    cfg = load_config()
    assert cfg.embeddings.model == "openai-vit-l-14"
    assert cfg.embeddings.hf_repo == "Xenova/clip-vit-large-patch14"
    assert Path(cfg.embeddings.model_dir) == tmp_path / "models/clip-vit-l-14"

    path = tmp_path / "config.yaml"
    path.write_text("embeddings:\n  model: openai\n  quantization: float32\n")
    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_MODEL", " LaIoN_ViT-L/14 ")
    cfg = load_config(path).resolve_defaults()
    assert cfg.embeddings.model == "laion-vit-l-14"
    assert cfg.embeddings.quantization == "fp32"
    assert cfg.embeddings.hf_repo == "immich-app/ViT-L-14__laion2b-s32b-b82k"
    assert Path(cfg.embeddings.model_dir) == tmp_path / "models/clip-vit-l-14-laion2b"

    path.write_text("embeddings:\n  model: laion\n  hf_repo: org/custom-clip\n")
    monkeypatch.delenv("KEYSTONE_EMBEDDINGS_MODEL")
    custom_default = load_config(path)
    custom_dir = Path(custom_default.embeddings.model_dir)
    assert custom_dir.parent == tmp_path / "models"
    assert custom_dir.name.startswith("clip-vit-l-14-laion2b-")
    assert custom_dir != tmp_path / "models/clip-vit-l-14-laion2b"

    path.write_text("embeddings:\n  model: laion\n  hf_repo: org/other-clip\n")
    other_default = load_config(path)
    assert Path(other_default.embeddings.model_dir) != custom_dir

    path.write_text("embeddings:\n  model: laion\n  hf_repo: org/custom-clip\n")
    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_MODEL_DIR", str(tmp_path / "custom"))
    cfg = load_config(path)
    clip = ClipOnnxEmbedder(cfg.embeddings)
    assert clip.clip_model == "laion-vit-l-14"
    assert clip.hf_repo == cfg.embeddings.hf_repo == "org/custom-clip"
    assert clip.model_dir == tmp_path / "custom"


def test_laion_rejects_ollama_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_BACKEND", "ollama")
    cfg = load_config()
    assert isinstance(create_embedder(cfg.embeddings), OllamaTextEmbedder)

    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_MODEL", "laion-vit-l-14")
    with pytest.raises(ValueError, match="laion-vit-l-14.*embeddings.backend: clip"):
        load_config()

    with pytest.raises(ValueError, match="laion-vit-l-14.*embeddings.backend: clip"):
        create_embedder(EmbeddingsConfig(backend="ollama", model="laion-vit-l-14"))


@pytest.mark.parametrize(
    ("model", "quantization", "error"),
    [
        ("unknown", "fp32", "Unsupported embeddings.model.*openai-vit-l-14.*laion-vit-l-14"),
        ("laion", "int8", "laion-vit-l-14.*embeddings.quantization: fp32"),
        ("laion", "fp16", "laion-vit-l-14.*embeddings.quantization: fp32"),
    ],
)
def test_clip_profile_rejects_invalid_config(tmp_path, monkeypatch, model, quantization, error):
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_MODEL", model)
    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_QUANTIZATION", quantization)
    with pytest.raises(ValueError, match=error):
        load_config()


@pytest.mark.parametrize("model", ["openai-vit-l-14", "laion-vit-l-14"])
async def test_clip_profile_tokenizer_and_onnx_contract(tmp_path, monkeypatch, model):
    laion = model == "laion-vit-l-14"
    if laion:
        tok_rel, text_rel, vision_rel = "textual/tokenizer.json", "textual/model.onnx", "visual/model.onnx"
        text_input = SimpleNamespace(name="text", type="tensor(int32)", shape=[1, 77])
        mask = []
        image_input = SimpleNamespace(name="image", shape=[1, 3, 224, 224])
        text_outputs = image_outputs = ["embedding", "other"]
    else:
        tok_rel, text_rel, vision_rel = "tokenizer.json", "onnx/text_model.onnx", "onnx/vision_model.onnx"
        text_input = SimpleNamespace(
            name="input_ids", type="tensor(int64)", shape=["batch", "sequence"]
        )
        mask = [SimpleNamespace(name="attention_mask", type="tensor(int64)", shape=text_input.shape)]
        image_input = SimpleNamespace(name="pixel_values", shape=["batch", 3, 224, 224])
        text_outputs = ["other", "text_embeds"]
        image_outputs = ["other", "image_embeds"]

    for relative in (tok_rel, text_rel, vision_rel):
        file = tmp_path / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()

    def from_file(path):
        assert Path(path) == tmp_path / tok_rel
        return SimpleNamespace(
            no_padding=lambda: None,
            enable_truncation=lambda n: None,
            token_to_id=lambda token: 49407 if token == "<|endoftext|>" else None,
            encode_batch=lambda texts: [
                SimpleNamespace(ids=[49406, *map(ord, text), 49407]) for text in texts
            ],
        )

    text_feeds, image_feeds = [], []

    def create_session(path, **kwargs):
        assert path in {tmp_path / text_rel, tmp_path / vision_rel}
        is_text = path == tmp_path / text_rel
        inputs = [*mask, text_input] if is_text else [image_input]
        outputs = text_outputs if is_text else image_outputs
        value_input = text_input if is_text else image_input
        expected_output = outputs[0 if laion else 1]

        def run(names, feed, *, check_openvino_outputs=True):
            assert names == ([expected_output] if check_openvino_outputs else None)
            assert set(feed) == {inp.name for inp in inputs}
            values = feed[value_input.name]
            (text_feeds if is_text else image_feeds).append(feed)
            for actual, expected in zip(values.shape, value_input.shape, strict=True):
                if isinstance(expected, int):
                    assert actual == expected
            expected_dtype = (np.int32 if laion else np.int64) if is_text else np.float32
            assert values.dtype == expected_dtype
            return [np.ones((len(values), 768), dtype=np.float32)]

        return SimpleNamespace(
            get_inputs=lambda: inputs,
            get_outputs=lambda: [SimpleNamespace(name=name) for name in outputs],
            get_providers=lambda: [CUDA_EP],
            run=run,
        ), CUDA_EP

    monkeypatch.setattr(Tokenizer, "from_file", staticmethod(from_file))
    monkeypatch.setattr(embedder, "create_onnx_session", create_session)
    clip = ClipOnnxEmbedder(EmbeddingsConfig(
        model=model, model_dir=str(tmp_path), auto_download=False
    ))
    buf = BytesIO()
    picture = Image.new("RGBA", (600, 448), (0, 128, 255, 255))
    picture.paste((255, 255, 0, 255), (0, 0, 32, 448))
    picture.paste((255, 255, 0, 255), (568, 0, 600, 448))
    picture.save(buf, "PNG")
    image = buf.getvalue()

    await clip.prepare()
    assert clip.status()["modelProfile"] == model
    assert clip.status()["provider"] == CUDA_EP and not clip.status()["textModelLoaded"]
    assert clip.model_name == "clip-ViT-L-14"
    assert len(await clip.embed_texts_batch(["AB", "C"])) == 2
    assert clip.status()["textModelLoaded"]
    assert len(await clip.embed_images_batch([image, image])) == 2
    assert len(await clip.embed_image_crops(image, [])) == 1
    await clip.close()

    assert len(text_feeds) == (3 if laion else 2)
    probe, first, *remaining = [feed[text_input.name] for feed in text_feeds]
    assert probe.shape == (1, 77)
    np.testing.assert_array_equal(probe[0, :2], [49406, 49407])
    np.testing.assert_array_equal(first[0, :4], [49406, ord("a"), ord("b"), 49407])
    if laion:
        np.testing.assert_array_equal(first[0, 4:], 49407)
        np.testing.assert_array_equal(remaining[0][0, :3], [49406, ord("c"), 49407])
    else:
        np.testing.assert_array_equal(first[1], [49406, ord("c"), 49407, 49407])
        np.testing.assert_array_equal(text_feeds[1]["attention_mask"], [[1, 1, 1, 1], [1, 1, 1, 0]])
        assert text_feeds[1]["attention_mask"].dtype == np.int64
    batches = [feed[image_input.name] for feed in image_feeds]
    assert [len(batch) for batch in batches] == ([1, 1, 1, 1] if laion else [1, 2, 1])
    rgb = np.array([0, 128, 255], dtype=np.float32) / 255
    mean, std = (
        (0.5, 0.5) if laion else ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
    )
    expected = ((rgb - mean) / std).reshape(1, 3, 1, 1)
    for batch in batches[1:]:
        np.testing.assert_allclose(batch, np.broadcast_to(expected, batch.shape), atol=1e-6)


def test_laion_download_pins_and_custom_repo(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        embedder, "_download_file",
        lambda url, dest, expected_sha256=None: calls.append((url, dest, expected_sha256)),
    )
    files = {
        "textual/tokenizer.json": "6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35",
        "textual/model.onnx": "6e2f5898775541b21035d50926d98adefbf289d1416c2076bced0eae0d08c386",
        "visual/model.onnx": "8c9582839bf76c0dbfc1b3a06aabb75cc88a00b50a6ce2d964c5f98d9e4b6ad4",
    }
    cfg = EmbeddingsConfig(model="laion", model_dir=str(tmp_path))
    ClipOnnxEmbedder(cfg)._ensure_files_sync()
    pinned_url = "https://huggingface.co/immich-app/ViT-L-14__laion2b-s32b-b82k/resolve/e5110eda8c77f29d31f35237287eb7fe0b4508a0"
    assert calls == [(f"{pinned_url}/{rel}", tmp_path / rel, sha) for rel, sha in files.items()]
    calls.clear()
    cfg.hf_repo = "org/custom-clip"
    ClipOnnxEmbedder(cfg)._ensure_files_sync()
    assert calls == [
        (f"https://huggingface.co/org/custom-clip/resolve/main/{rel}", tmp_path / rel, None)
        for rel in files
    ]


def test_clip_semantic_cache_isolates_profile_and_repo_in_shared_directory(tmp_path):
    def cache_path(model, hf_repo=""):
        clip = ClipOnnxEmbedder(EmbeddingsConfig(
            model=model, hf_repo=hf_repo, model_dir=str(tmp_path)
        ))
        vocab = RamTagVocabulary(tags={"person"})
        return SemanticTagIndex(vocab, clip, cache_dir=clip.model_dir)._cache_path(["person"])

    assert cache_path("openai") == cache_path("openai-vit-l-14", "Xenova/clip-vit-large-patch14")
    assert len({cache_path("openai"), cache_path("laion"), cache_path("laion", "org/custom-clip")}) == 3


async def test_clip_semantic_cache_tracks_text_weights_on_disk(tmp_path):
    clip = ClipOnnxEmbedder(EmbeddingsConfig(model="laion", model_dir=str(tmp_path)))
    vocab = RamTagVocabulary(tags={"person"})
    index = SemanticTagIndex(vocab, clip, cache_dir=clip.model_dir)

    async def fake_embed(texts, *, batch_size=64):
        clip._text_path.parent.mkdir(parents=True, exist_ok=True)
        if not clip._text_path.is_file():
            clip._text_path.write_bytes(b"custom-weights")
        if not clip._tokenizer_path.is_file():
            clip._tokenizer_path.write_bytes(b"custom-tok")
        return [[1.0] + [0.0] * 767 for _ in texts]

    clip.embed_texts_batch = fake_embed  # type: ignore[method-assign]
    assert await index.prepare() is True
    assert index.cache_hit is False
    custom_cache = index._cache_path(["person"])

    # Reload with the same weights on disk -> cache hit.
    index2 = SemanticTagIndex(vocab, clip, cache_dir=clip.model_dir)
    assert await index2.prepare() is True
    assert index2.cache_hit is True

    # Replacing the text model weights in the same directory invalidates the cache key.
    clip._text_path.write_bytes(b"pinned-immich-weights-replaced")
    assert index._cache_path(["person"]) != custom_cache
