import subprocess
import sys
import textwrap


def test_core_imports_and_runs_without_onnxruntime():
    # A meta-path hook makes onnxruntime and tokenizers unimportable, as in a core-only install.
    script = textwrap.dedent(
        """
        import asyncio, io, sys

        class Block:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in {"onnxruntime", "tokenizers"}:
                    raise ImportError(f"blocked {name}")
                return None

        sys.meta_path.insert(0, Block())
        from PIL import Image
        import keystone_perception
        from keystone_perception import FrameInput, PerceptionRequest, analyze_event
        from keystone_perception import onnx_adapters, vlm, wildlife, crops, reflection, motion_detector
        from keystone_perception import cloud_adapters, server, local_models
        from pathlib import Path
        built = local_models.local_models(Path("models"), env={})
        assert set(built) == {"detectors", "embedders"}
        assert set(built["detectors"]) == {"yolox"} and set(built["embedders"]) == {"clip"}
        assert server.build_service(server.ServerSettings(), vision_client=object()).available_detectors == ["none", "motion_diff"]
        from keystone_perception.vlm import VisionResult

        class Vision:
            async def describe(self, images, **kwargs):
                return VisionResult(description="A person walks by.", tags=["person"], subjects=["person"])

        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (90, 90, 90)).save(buf, format="JPEG")
        req = PerceptionRequest(frames=(FrameInput(id="f1", timestamp_ms=0, image_bytes=buf.getvalue()),))
        result = asyncio.run(analyze_event(req, vision_client=Vision()))
        assert result.caption == "A person walks by.", result
        try:
            onnx_adapters.YoloxOnnxDetector(None)
        except ImportError:
            pass
        else:
            raise AssertionError("ONNX adapters must refuse to run without onnxruntime")
        assert "onnxruntime" not in sys.modules and "tokenizers" not in sys.modules
        print("ok")
        """
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
