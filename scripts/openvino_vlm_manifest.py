#!/usr/bin/env python3
"""Pin the built-in OpenVINO caption models to a Hugging Face commit, with each file's size and SHA-256.

    python scripts/openvino_vlm_manifest.py > src/keystone/data/openvino_vlm_models.json

Keystone downloads these files on first use of ``vision.provider: openvino`` and checks every hash.
Re-run it to move a model to a newer upstream commit, then review the diff.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request

MODELS = {
    "qwen3-vl-2b": ("OpenVINO/Qwen3-VL-2B-Instruct-int4-ov", "Qwen3-VL 2B"),
    "qwen3-vl-4b": ("OpenVINO/Qwen3-VL-4B-Instruct-int4-ov", "Qwen3-VL 4B"),
    "qwen3-vl-8b": ("OpenVINO/Qwen3-VL-8B-Instruct-int4-ov", "Qwen3-VL 8B"),
}
API = "https://huggingface.co/api/models/{repo}"
RAW = "https://huggingface.co/{repo}/resolve/{rev}/{path}"
SKIP = {".gitattributes", "README.md"}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "keystone-manifest"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def main() -> None:
    out = {}
    for key, (repo, label) in MODELS.items():
        rev = json.loads(get(API.format(repo=repo)))["sha"]
        tree = json.loads(get(API.format(repo=repo) + f"/tree/{rev}?recursive=true"))
        files = {}
        for item in tree:
            if item.get("type") != "file" or item["path"] in SKIP:
                continue
            lfs = item.get("lfs")
            if lfs:  # large files: Hugging Face reports their SHA-256
                sha = lfs["oid"]
            else:    # small files: hash the content
                sha = hashlib.sha256(get(RAW.format(repo=repo, rev=rev, path=item["path"]))).hexdigest()
            files[item["path"]] = {"size": item["size"], "sha256": sha}
        out[key] = {"repo": repo, "revision": rev, "label": label,
                    "size": sum(f["size"] for f in files.values()), "files": dict(sorted(files.items()))}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
