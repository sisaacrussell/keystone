"""Daymark clip endpoints sharing Keystone's server lifecycle and inference slots."""

import asyncio
import base64
import io
import math
import tempfile
import time
from contextlib import nullcontext
from functools import partial
from operator import itemgetter
from pathlib import Path

import aiohttp
from aiohttp import web
from PIL import Image

from .geometry import iou_xyxy
from .pipeline import UnsupportedAdapterError

VIDEO_LIMIT = 10 * 1024 * 1024
IMAGE_LIMIT = 4 * 1024 * 1024


def map_subject_kind(label):
    label = label.strip().lower()
    if label in {"person", "human", "pedestrian"}:
        return "person"
    if label in {"vehicle", "car", "truck", "bus", "bike", "bicycle", "motorcycle", "suv", "van"}:
        return "vehicle"
    if label in {
        "animal",
        "dog",
        "cat",
        "bird",
        "horse",
        "sheep",
        "cow",
        "bear",
        "deer",
        "elephant",
        "zebra",
        "giraffe",
    }:
        return "animal"
    return None


_corners = itemgetter("x1", "y1", "x2", "y2")


def subject_boxes(detections):
    for box in detections:
        kind = map_subject_kind(box.label)
        if kind:
            # Keystone BoundingBox coordinates are already relative to the source frame.
            bounds = {
                key: min(1.0, max(0.0, float(getattr(box, key))))
                for key in ("confidence", "x1", "y1", "x2", "y2")
            }
            yield {"kind": kind, "label": box.subclass or box.label, **bounds}


def classify_diff(baseline, current, iou_threshold=0.55):
    previous = [(box["kind"], _corners(box)) for box in subject_boxes(baseline)]
    active, static = [], []
    for box in subject_boxes(current):
        corners = _corners(box)
        stationary = any(
            kind == box["kind"] and iou_xyxy(old, corners) >= iou_threshold
            for kind, old in previous
        )
        (static if stationary else active).append(box)
    return {
        key: sorted(boxes, key=lambda box: box["confidence"], reverse=True)[:32]
        for key, boxes in (("active_subjects", active), ("static_subjects", static))
    }


DETECTABLE_KINDS = {"person", "vehicle", "animal"}
SUBJECT_KINDS = DETECTABLE_KINDS | {"package", "none"}


async def run_process(command, timeout=10):
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return process.returncode, stdout


def seek_args(timestamp_sec):
    # -ss before -i only jumps to a nearby keyframe. A second -ss after -i
    # decodes forward to timestamp_sec. Clips of a second or less decode from the start.
    if timestamp_sec <= 1:
        return [], ["-ss", str(timestamp_sec)]
    fast = timestamp_sec - 1
    return ["-ss", str(fast)], ["-ss", "1"]


def frame_command(ffmpeg, path, max_width, pre, post):
    return [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        *pre,
        "-f",
        "mov",
        "-protocol_whitelist",
        "file",
        "-i",
        str(path),
        *post,
        "-frames:v",
        "1",
        "-vf",
        f"scale='min({max_width},iw)':-2",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "pipe:1",
    ]


async def extract_jpeg_at(ffmpeg, path, timestamp_sec, max_width):
    pre, post = seek_args(timestamp_sec)
    for command in (
        frame_command(ffmpeg, path, max_width, pre, post),
        frame_command(ffmpeg, path, max_width, ["-sseof", "-0.5"], []),
    ):
        code, jpeg = await run_process(command)
        if jpeg and code == 0:
            return jpeg
    return None


async def media_duration(path):
    code, out = await run_process(
        [
            "ffprobe",
            "-v",
            "error",
            "-f",
            "mov",
            "-protocol_whitelist",
            "file",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    if code != 0:
        return None
    try:
        duration = float(out)
    except ValueError:
        return None
    return duration if duration > 0 else None


def probe_time(timestamp, delta, duration):
    target = max(0.0, timestamp + delta)
    if duration is not None:
        target = min(target, max(0.0, duration - 0.05))
    if abs(target - timestamp) < 0.05:
        return None
    return target


def read_subject_kind(body):
    if "subject_kind" not in body:
        return None
    kind = body["subject_kind"]
    if not isinstance(kind, str) or kind not in SUBJECT_KINDS:
        raise ValueError("Invalid subject kind")
    return kind


def read_hint_box(body):
    if "hint_box" not in body or body["hint_box"] is None:
        return None
    hint = body["hint_box"]
    if not isinstance(hint, dict):
        raise ValueError("Invalid hint")
    box = {key: number(hint.get(key), 0, 1) for key in ("x", "y", "w", "h")}
    if (
        box["x"] >= 1
        or box["y"] >= 1
        or box["w"] <= 0
        or box["h"] <= 0
        or box["x"] + box["w"] > 1.0001
        or box["y"] + box["h"] > 1.0001
    ):
        raise ValueError("Invalid hint")
    return box


def best_subject(detections, kind, hint=None):
    matches = [box for box in subject_boxes(detections) if box["kind"] == kind]
    if not matches:
        return None
    if not hint or len(matches) == 1:
        return max(matches, key=lambda box: box["confidence"])

    def distance(box):
        dx = (box["x1"] + box["x2"]) / 2 - (hint["x"] + hint["w"] / 2)
        dy = (box["y1"] + box["y2"]) / 2 - (hint["y"] + hint["h"] / 2)
        return dx * dx + dy * dy

    return min(matches, key=lambda box: (distance(box), -box["confidence"]))


def region_from_box(box):
    if box is None:
        return None
    x1, y1, x2, y2 = (round(box[key], 6) for key in ("x1", "y1", "x2", "y2"))
    width, height = round(x2 - x1, 6), round(y2 - y1, 6)
    if width <= 0 or height <= 0:
        return None
    return {"x": x1, "y": y1, "w": width, "h": height}


async def detect(service, frames):
    try:
        return await service._adapter("detector", "yolox").detect(frames)
    except (UnsupportedAdapterError, RuntimeError, ImportError, OSError) as exc:
        raise web.HTTPServiceUnavailable() from exc


async def grounded_region(service, jpeg, kind, hint):
    found = await detect(service, [jpeg])
    chosen = best_subject(found[-1] if found else [], kind, hint)
    return region_from_box(chosen)


def validate_media_url(url):
    if not isinstance(url, str) or not url.startswith("http://media.internal/"):
        raise ValueError("Expected a media.internal URL")


def decode_media(encoded, limit):
    if not isinstance(encoded, str) or not encoded or len(encoded) > 4 * ((limit + 2) // 3):
        raise ValueError("Invalid inline media")
    data = base64.b64decode(encoded, validate=True)
    if len(data) > limit:
        raise ValueError("Media too large")
    return data


async def read_media(session, body, prefix, limit, *, optional=False):
    url_key = prefix + "media_url"
    data_key = prefix + ("image_base64" if prefix else "video_base64")
    if url_key in body:
        validate_media_url(body[url_key])
    if data_key in body:
        return decode_media(body[data_key], limit)
    if url_key not in body:
        if optional:
            return None
        raise ValueError("Missing media source")

    try:
        async with session.get(body[url_key], allow_redirects=False) as response:
            if response.status != 200:
                raise web.HTTPBadGateway()
            if (response.content_length or 0) > limit:
                raise ValueError("Media too large")
            data = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                if len(data) + len(chunk) > limit:
                    raise ValueError("Media too large")
                data.extend(chunk)
            return bytes(data)
    except (TimeoutError, aiohttp.ClientError) as exc:
        raise web.HTTPBadGateway() from exc


def number(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError("Invalid numeric parameter")
    return value


async def select_frame(service, ffmpeg, video, timestamp, width, kind, hint):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clip.mp4"
        await asyncio.to_thread(path.write_bytes, video)
        jpeg = await extract_jpeg_at(ffmpeg, path, timestamp, width)
        if not jpeg:
            raise ValueError("Cannot extract a frame from this clip")
        region = None
        if kind in DETECTABLE_KINDS:
            region = await grounded_region(service, jpeg, kind, hint)
            if region is None:
                duration = await media_duration(path)
                for delta in (-0.5, 0.5):
                    probe = probe_time(timestamp, delta, duration)
                    if probe is None:
                        continue
                    alt = await extract_jpeg_at(ffmpeg, path, probe, width)
                    if not alt or alt == jpeg:
                        continue
                    region = await grounded_region(service, alt, kind, hint)
                    if region is not None:
                        jpeg = alt
                        break
        return jpeg, region


async def extract_frame(service, body, *, ffmpeg, extraction_slots):
    timestamp = number(body.get("timestamp_sec"), 0, 600)
    width = number(body.get("max_width", 1280), 160, 1920)
    if int(width) != width:
        raise ValueError("Expected integer width")
    kind = read_subject_kind(body)
    hint = read_hint_box(body)
    crop = body.get("return_subject_crop", False)
    if not isinstance(crop, bool):
        raise ValueError("Invalid crop flag")
    padding = number(body.get("crop_padding", 0.15), 0, 0.5)
    video = await read_media(service.session, body, "", VIDEO_LIMIT)
    async with extraction_slots:
        jpeg, region = await select_frame(service, ffmpeg, video, timestamp, int(width), kind, hint)
    result = await asyncio.to_thread(
        frame_result, jpeg, (region or hint) if crop else None, padding
    )
    if kind is not None:
        result["thumbnail_region"] = region
    return result


def frame_result(jpeg, box, padding):
    with Image.open(io.BytesIO(jpeg)) as image:
        result = {
            "image_base64": base64.b64encode(jpeg).decode("ascii"),
            "mime_type": "image/jpeg",
            "width": image.width,
            "height": image.height,
        }
        if box:

            def bounds(start, size, pixels):
                return (
                    max(0, math.floor((start - padding * size) * pixels)),
                    min(pixels, math.ceil((start + size + padding * size) * pixels)),
                )

            left, right = bounds(box["x"], box["w"], image.width)
            top, bottom = bounds(box["y"], box["h"], image.height)
            crop = image.crop((left, top, right, bottom))
            output = io.BytesIO()
            crop.save(output, format="JPEG", quality=90)
            result.update(
                subject_crop_base64=base64.b64encode(output.getvalue()).decode("ascii"),
                subject_crop_mime_type="image/jpeg",
                subject_crop_width=crop.width,
                subject_crop_height=crop.height,
            )
    return result


def verify_image(frame, *, jpeg_only=False):
    try:
        with Image.open(io.BytesIO(frame)) as image:
            if jpeg_only and image.format != "JPEG":
                raise ValueError("Expected JPEG")
            image.verify()
        # Pillow requires reopening after verify(), which does not decode JPEG pixels.
        with Image.open(io.BytesIO(frame)) as image:
            image.load()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image") from exc


async def detect_diff(service, body):
    threshold = number(body.get("iou_threshold", 0.55), 0.1, 0.95)
    current = await read_media(service.session, body, "current_", IMAGE_LIMIT)
    baseline = await read_media(service.session, body, "baseline_", IMAGE_LIMIT, optional=True)
    frames = [current] if baseline is None else [baseline, current]
    for frame in frames:
        await asyncio.to_thread(verify_image, frame)
    boxes = await detect(service, frames)
    return classify_diff(boxes[0] if baseline is not None else [], boxes[-1], threshold)


async def vlm_json(service, body, *, vision_slot):
    prompt = body.get("prompt")
    system = body.get("system_prompt", "")
    name = body.get("schema_name", "daymark_response")
    schema = body.get("schema")
    tokens = number(body.get("max_tokens", 1200), 64, 8192)
    temperature = number(body.get("temperature", 0.1), 0, 2)
    images = body.get("images", [])
    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or len(prompt) > 32000
        or not isinstance(system, str)
        or not isinstance(name, str)
        or not name.strip()
        or ("schema" in body and not isinstance(schema, dict))
        or type(tokens) is not int
        or not isinstance(images, list)
        or len(images) > 12
    ):
        raise ValueError("Invalid JSON generation request")
    frames, labels = [], []
    for index, item in enumerate(images, 1):
        if not isinstance(item, dict) or item.get("mime_type", "image/jpeg") != "image/jpeg":
            raise ValueError("Expected JPEG")
        label = item.get("label", "")
        if not isinstance(label, str):
            raise ValueError("Invalid label")
        if label.strip():
            labels.append(f"Image {index}: {label.strip()}")
        frame = decode_media(item.get("image_base64"), IMAGE_LIMIT)
        await asyncio.to_thread(verify_image, frame, jpeg_only=True)
        frames.append(frame)

    client = service.vision_client
    if not getattr(client, "json_ready", False):
        raise web.HTTPServiceUnavailable()
    try:
        async with vision_slot():
            return await client.generate_json(
                "\n".join([*labels, prompt]),
                frames,
                system_prompt=system,
                schema=schema,
                schema_name=name,
                max_tokens=tokens,
                temperature=temperature,
            )
    except Exception as exc:
        raise web.HTTPBadGateway() from exc


def register_routes(
    app, service, *, authorize=None, external_origin=None, ffmpeg="ffmpeg", vision_slot=None
):
    """Share handlers without raising the body limit for unrelated dashboard routes."""

    def endpoint(handler, limit):
        async def handle(request):
            authenticated = authorize and authorize(request)
            if request.content_type != "application/json":
                raise web.HTTPUnsupportedMediaType()
            if external_origin is not None and not authenticated:
                expected = external_origin or f"{request.scheme}://{request.host}"
                origin = request.headers.get("Origin")
                if origin is not None and origin != expected:
                    raise web.HTTPForbidden()
            if service is None:
                return web.json_response({"error": "Perception unavailable"}, status=503)
            started = time.monotonic()
            try:
                body = await request.clone(client_max_size=limit * 1024 * 1024).json()
                if not isinstance(body, dict):
                    raise ValueError("Expected JSON object")
                result = await handler(service, body)
            except (FileNotFoundError, web.HTTPServiceUnavailable):
                return web.json_response({"error": "Service unavailable"}, status=503)
            except (ValueError, RecursionError, web.HTTPRequestEntityTooLarge, TimeoutError):
                return web.json_response({"error": "Invalid media or request"}, status=400)
            except web.HTTPBadGateway:
                return web.json_response({"error": "Upstream request failed"}, status=502)
            result["duration_ms"] = (time.monotonic() - started) * 1000
            return web.json_response(result)

        return handle

    extract = partial(extract_frame, ffmpeg=ffmpeg, extraction_slots=asyncio.Semaphore(2))
    app.router.add_post("/v1/extract-frame", endpoint(extract, 15))
    app.router.add_post("/v1/detect-diff", endpoint(detect_diff, 12))
    app.router.add_post("/v1/vlm/json", endpoint(partial(vlm_json, vision_slot=vision_slot or nullcontext), 66))
