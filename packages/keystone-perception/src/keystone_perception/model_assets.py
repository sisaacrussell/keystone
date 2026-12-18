"""Pinned YOLOX and int8 CLIP weights for the perception server's local models.

The files are downloaded on first use and checked against these SHA-256 digests.
No weights ship in the package. Keystone's AI Port detector imports the YOLOX
table from here so both hosts pin the same files.
"""

from __future__ import annotations

CLIP_DIM = 768
CLIP_IMAGE_SIZE = 224
CLIP_HF_REPO = "Xenova/clip-vit-large-patch14"
CLIP_HF_REVISION = "c307790166907339eed5a9a53a249af534102536"
# tokenizer.json plus the int8 text and vision encoders. The perception server
# always loads this profile so a container does not have to fetch fp32 weights.
CLIP_INT8_SHA256: dict[str, str] = {
    "tokenizer.json": "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85",
    "onnx/text_model_int8.onnx": "10b25d20d2649b01f9cf244c741849c7d72fb15b9fe1ff594c11bbb78b1e18dc",
    "onnx/vision_model_int8.onnx": "d6eac98fc74a89ef2e50ba635c6b4c7f005dd324dcc6aeb6be89872f58d7b3fd",
}

# variant -> (download URL, square model input in pixels)
YOLOX_URLS: dict[str, tuple[str, int]] = {
    "yolox_tiny": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
        416,
    ),
    "yolox_s": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        640,
    ),
    "yolox_m": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx",
        640,
    ),
    "yolox_l": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx",
        640,
    ),
}

YOLOX_SHA256: dict[str, str] = {
    "yolox_tiny": "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    "yolox_s": "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    "yolox_m": "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
    "yolox_l": "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
}
