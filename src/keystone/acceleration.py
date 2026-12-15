"""Shared hardware diagnostics for the daemon and doctor."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any

from . import hw_probe
from .ort_runtime import (
    MIGRAPHX_EP,
    OPENVINO_EP,
    available_providers,
    openvino_targets_gpu,
    probe_openvino_status,
)

if TYPE_CHECKING:
    from .config import AccelerationConfig


_VAAPI_DRIVER_HINT = (
    "FFmpeg's VA-API probe failed on an accessible render node. "
    "Check FFmpeg's VA-API support for device initialization and video processing (scale_vaapi). "
    "Install the matching userspace driver "
    "(intel-media-va-driver for recent Intel GPUs or mesa-va-drivers for AMD). "
    "Keystone's standard Docker images include only the AMD VA-API driver. "
    "For Intel GPUs in Docker, use the -intel image (docker-compose.intel.yml)."
)
_VAAPI_PLATFORM_HINT = (
    "Keystone's VA-API decode requires Linux. "
    "Set acceleration.ffmpeg_hwaccel to auto to select the platform backend."
)
_VIDEOTOOLBOX_HINT = (
    "VideoToolbox requires macOS and an FFmpeg build that lists videotoolbox in ffmpeg -hwaccels."
)


def explicit_decode_warning(accel: AccelerationConfig, ffmpeg_path: str) -> str | None:
    """Explain why the AI Port cannot use an explicitly requested decode backend."""
    mode = accel.ffmpeg_hwaccel
    if not accel.enabled or mode not in {"vaapi", "videotoolbox"}:
        return None

    device = accel.ffmpeg_device
    backend, _ = hw_probe.probe_video_decode(ffmpeg_path, mode, device)
    if backend is not None:
        return None

    if mode == "videotoolbox":
        hint = _VIDEOTOOLBOX_HINT
    elif sys.platform != "linux":
        hint = _VAAPI_PLATFORM_HINT
    elif not hw_probe.probe_vaapi_device(device):
        hint = (
            f"{device} is missing or not accessible. Pass the render device through to the "
            "container or VM, or set acceleration.ffmpeg_device to an accessible render node."
        )
    else:
        hint = f"{_VAAPI_DRIVER_HINT} The configured render node is {device}."
    return f"AI Port will decode video in software (acceleration.ffmpeg_hwaccel={mode}). {hint}"


def _access_hint(path: str, gid: int, owner: str) -> str:
    if hw_probe.permissions_allow_rw(path):
        # The kernel's device policy (cgroup) denies the node despite its permissions.
        return (
            f"{path} is blocked although its permissions give Keystone read/write access. "
            "Pass the device through to the container or VM, for example with Docker's --device option."
        )
    return (
        f"{path} requires read/write access. Give the Keystone process access via "
        f"{owner} owning group (GID {gid})."
    )


def acceleration_diagnostics(accel: AccelerationConfig, ffmpeg_path: str) -> dict[str, Any]:
    nodes = hw_probe.probe_render_nodes()
    gpu_nodes = hw_probe.probe_gpu_device_files()
    providers = available_providers()
    hints = []
    devices: tuple[tuple[str, str], ...] | None = None
    if not accel.enabled:
        backend, device = None, None
    else:
        mode = accel.ffmpeg_hwaccel
        backend, device = hw_probe.probe_video_decode(ffmpeg_path, mode, accel.ffmpeg_device)

        spec = accel.openvino_device.upper()
        wants_migraphx = accel.provider == "migraphx"
        wants_openvino = accel.provider == "openvino" or (accel.provider == "auto" and OPENVINO_EP in providers)
        wants_openvino_gpu = wants_openvino and (spec == "AUTO" or openvino_targets_gpu(spec))
        if accel.provider == "openvino" and OPENVINO_EP not in providers:
            hints.append("Install Keystone's OpenVINO extra in the runtime environment to enable the ONNX Runtime provider.")
        elif wants_openvino:
            probe = probe_openvino_status()
            devices = probe.devices
            if probe.crashed:
                hints.append(
                    f"{probe.error}. Falling back to CPU. On older Intel GPUs (Gen 9/9.5 such as UHD 630) "
                    "or incompatible runtimes, use CPU mode (KEYSTONE_ACCEL=cpu or acceleration.enabled: false)."
                )
            elif devices is None:
                hints.append(
                    "Keystone could not enumerate OpenVINO devices. Check that the OpenVINO Python package "
                    "can load in the runtime environment."
                )
        if wants_migraphx and MIGRAPHX_EP not in providers:
            hints.append(
                f"MIGraphX requires an ONNX Runtime build with {MIGRAPHX_EP}. "
                "The standard Docker image ships CPU-only ONNX Runtime. "
                "Install a compatible ROCm/MIGraphX build or set acceleration.provider to cpu."
            )

        if sys.platform == "linux":
            if wants_migraphx:
                kfd = hw_probe.probe_device_access(hw_probe.KFD_DEVICE)
                if kfd is None:
                    hints.append(
                        "No /dev/kfd device found. Check the AMD GPU driver and pass /dev/kfd "
                        "and /dev/dri through to the container or VM."
                    )
                elif not kfd.accessible:
                    hints.append(_access_hint(str(hw_probe.KFD_DEVICE), kfd.gid, "the device's"))
            amd_nodes = (
                {node for node in nodes if node.vendor == "AMD" or node.vendor_id is None}
                if wants_migraphx
                else set()
            )
            needs_dri = mode == "vaapi" or (accel.provider == "openvino" and wants_openvino_gpu)
            if not nodes and (
                wants_migraphx or (needs_dri and not hw_probe.probe_vaapi_device(accel.ffmpeg_device))
            ):
                hints.append("No /dev/dri render nodes found. Check the host GPU driver and pass the render device through to the container or VM.")
            elif wants_migraphx and not amd_nodes:
                hints.append("No AMD /dev/dri render node found. Pass the AMD GPU's render device through to the container or VM.")

            candidates = hw_probe.vaapi_candidates(mode, accel.ffmpeg_device)
            for node in nodes:
                decode_needs_node = not backend and (node.path in candidates or (mode == "auto" and not candidates))
                if not node.accessible and (node in amd_nodes or wants_openvino_gpu or decode_needs_node):
                    hints.append(_access_hint(node.path, node.gid, "the render node's"))

            if (
                wants_openvino_gpu and devices and all(device_id == "CPU" for device_id, _ in devices)
                and any(node.accessible and node.vendor == "Intel" for node in nodes)
            ):
                hints.append(
                    "OpenVINO sees only CPU despite an accessible Intel render node. "
                    "Check for intel-opencl-icd or libze-intel-gpu1 in Keystone's runtime environment."
                )

            if not backend:
                if any(hw_probe.probe_vaapi_device(path) for path in candidates):
                    hints.append(_VAAPI_DRIVER_HINT)
                elif candidates and nodes and not os.path.exists(accel.ffmpeg_device):
                    hints.append(f"{accel.ffmpeg_device} is missing. Set acceleration.ffmpeg_device to an accessible render node.")
        elif mode == "vaapi":
            hints.append(_VAAPI_PLATFORM_HINT)

        if (mode == "videotoolbox" or (mode == "auto" and sys.platform == "darwin")) and not backend:
            hints.append(_VIDEOTOOLBOX_HINT)

    return {
        "openvinoDevices": [{"id": device_id, "name": name} for device_id, name in devices or ()],
        "hardware": {
            "renderNodes": [
                {
                    "path": node.path, "accessible": node.accessible, "gid": node.gid,
                    "vendor": node.vendor, "vendorId": node.vendor_id, "deviceId": node.device_id,
                }
                for node in nodes
            ],
            "gpuDeviceFiles": list(gpu_nodes),
            "videoDecode": {"ready": backend is not None, "backend": backend or "software", "device": device},
        },
        "diagnostics": hints,
    }
