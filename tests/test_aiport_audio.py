"""AI Port Smart Audio detection: Silero VAD, YAMNet ONNX, AudioEventTracker, EventSmartAudio & FLV audio retry."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import stat
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import keystone.aiport as aiport_mod
import keystone.aiport_audio as audio_mod
from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_audio import (
    ALL_PROTECT_AUDIO_TYPES,
    AUDIO_SETTINGS_KEY_MAP,
    AUDIOSET_AIR_HORN,
    AUDIOSET_ALARM,
    AUDIOSET_AMBULANCE_SIREN,
    AUDIOSET_ANIMAL,
    AUDIOSET_BABY_CRY,
    AUDIOSET_BARK,
    AUDIOSET_BEEP,
    AUDIOSET_BIRD,
    AUDIOSET_BLENDER,
    AUDIOSET_BREAKING,
    AUDIOSET_BREATHING,
    AUDIOSET_CAR_ALARM,
    AUDIOSET_CHILD_SPEECH,
    AUDIOSET_CHINK_CLINK,
    AUDIOSET_CIVIL_SIREN,
    AUDIOSET_CONVERSATION,
    AUDIOSET_COO,
    AUDIOSET_COUGH,
    AUDIOSET_CUTLERY,
    AUDIOSET_DISHES,
    AUDIOSET_DOG,
    AUDIOSET_FIRE_ALARM,
    AUDIOSET_FIRE_ENGINE_SIREN,
    AUDIOSET_GLASS,
    AUDIOSET_HOOT,
    AUDIOSET_LAUGHTER,
    AUDIOSET_MICROWAVE,
    AUDIOSET_MUSIC,
    AUDIOSET_OWL,
    AUDIOSET_PIGEON,
    AUDIOSET_POLICE_SIREN,
    AUDIOSET_SHATTER,
    AUDIOSET_SHOUT,
    AUDIOSET_SINK,
    AUDIOSET_SIREN,
    AUDIOSET_SMASH_CRASH,
    AUDIOSET_SMOKE_ALARM,
    AUDIOSET_SPEECH,
    AUDIOSET_THUMP,
    AUDIOSET_VACUUM,
    AUDIOSET_VEHICLE_HORN,
    AUDIOSET_WATER_TAP,
    AUDIOSET_WHISPERING,
    AUDIOSET_WILD_ANIMALS,
    AUDIOSET_WIND,
    CONTEXT_SAMPLES,
    FRAME_MS,
    SILERO_SILENCE_SKIP_FRAMES,
    SILERO_VAD_SHA256,
    WINDOW_SAMPLES,
    YAMNET_AUDIO_TYPES,
    YAMNET_HOP_SAMPLES,
    YAMNET_NUM_CLASSES,
    YAMNET_SHA256,
    YAMNET_WINDOW_SAMPLES,
    AlarmRule,
    AudioEventTracker,
    SileroVadDetector,
    SileroVadStreamState,
    SpeechEventTracker,
    TrailingAudioBuffer,
    YamnetAudioClassifier,
    YamnetStreamState,
    build_smart_audio_payload,
    dbfs_to_level,
    dbfs_to_rms,
    ensure_silero_vad_model,
    ensure_yamnet_model,
    format_yamnet_diagnostics,
    parse_audio_events_settings,
    pcm_s16le_to_float32,
    rms_to_dbfs,
    score_yamnet_alarms,
    score_yamnet_speech,
)
from keystone.aiport_detector import Detection
from keystone.aiport_flv import (
    DEFAULT_AUDIO_HEADER_TIMEOUT,
    FlvStreamRelay,
    _amf0_string,
    build_flv_tag,
    encode_amf0_object,
    terminate_process,
)
from keystone.brand import env_var
from keystone.config import Config, load_config

CAM = "AABBCCDDEEFF"
PROTECT_AUDIO_TYPES = {
    "alrmSmoke",
    "alrmCmonx",
    "alrmSiren",
    "alrmBabyCry",
    "alrmSpeak",
    "alrmBark",
    "alrmBurglar",
    "alrmCarHorn",
    "alrmGlassBreak",
}
REQUIRED_KEYS = {
    "deviceID",
    "clockMonotonic",
    "clockStream",
    "clockStreamRate",
    "clockWall",
    "eventId",
    "leveldB",
    "levels",
    "loudNoise",
    "soundLoss",
} | PROTECT_AUDIO_TYPES


def _assert_protect_payload(p: dict[str, Any], edge: str) -> None:
    """Mirror Protect 7.3.74 audioMessageAjvParseRaw + onAudioAlarm expectations."""
    assert REQUIRED_KEYS <= set(p)
    assert p["deviceID"] == CAM
    for key in ("clockMonotonic", "clockStream", "clockWall", "eventId", "levels"):
        assert isinstance(p[key], int) and not isinstance(p[key], bool), key
    assert p["clockStreamRate"] == 1000
    assert isinstance(p["leveldB"], float) and -90.0 <= p["leveldB"] <= 0.0
    assert 0 <= p["levels"] <= 100
    assert p["loudNoise"] == "none" and p["soundLoss"] == "none"
    assert p["alrmSpeak"] == edge
    assert all(p[k] == "none" for k in PROTECT_AUDIO_TYPES - {"alrmSpeak"})
    if edge == "leave":
        # onAudioAlarm: Object.values(AUDIO_TYPES).every(e => f[e] && ["leave","none"].includes(f[e]))
        assert all(p[k] in {"leave", "none"} for k in PROTECT_AUDIO_TYPES)


# --------------------------------------------------------------------------------------------
# Wire schema
# --------------------------------------------------------------------------------------------


def test_build_smart_audio_payload_matches_protect_schema():
    assert set(ALL_PROTECT_AUDIO_TYPES) == PROTECT_AUDIO_TYPES
    for edge in ("enter", "moving", "leave"):
        p = build_smart_audio_payload(
            device_id="aabbccddeeff",
            edge=edge,
            event_id=7,
            clock_wall=1_700_000_000_123,
            clock_stream=45_000,
            clock_monotonic=999,
            level_db=-23.456,
        )
        _assert_protect_payload(p, edge)
        assert p["eventId"] == 7
        assert p["leveldB"] == -23.46
    # Level clamping and explicit levels override
    loud = build_smart_audio_payload(
        device_id=CAM, edge="enter", event_id=1, clock_wall=1, clock_stream=1,
        clock_monotonic=1, level_db=12.0, levels=250,
    )
    assert loud["leveldB"] == 0.0 and loud["levels"] == 100
    with pytest.raises(ValueError):
        build_smart_audio_payload(
            device_id=CAM, edge="start", event_id=1, clock_wall=1, clock_stream=1,
            clock_monotonic=1, level_db=-20,
        )


def test_level_helpers():
    assert rms_to_dbfs(0.0) == -90.0
    assert rms_to_dbfs(float("nan")) == -90.0
    assert rms_to_dbfs(1.0) == 0.0
    assert rms_to_dbfs(0.1) == pytest.approx(-20.0)
    assert dbfs_to_rms(-90.0) == 0.0
    assert dbfs_to_rms(-100.0) == 0.0
    assert dbfs_to_rms(float("nan")) == 0.0
    assert dbfs_to_rms(-20.0) == pytest.approx(0.1)
    assert dbfs_to_rms(0.0) == pytest.approx(1.0)
    assert dbfs_to_level(-90.0) == 0 and dbfs_to_level(0.0) == 100 and dbfs_to_level(-45.0) == 50
    pcm = np.array([0, 16384, -32768, 32767], dtype="<i2").tobytes() + b"\x01"
    floats = pcm_s16le_to_float32(pcm)
    assert floats.dtype == np.float32 and floats.shape == (4,)
    assert floats[1] == 0.5 and floats[2] == -1.0


# --------------------------------------------------------------------------------------------
# SpeechEventTracker
# --------------------------------------------------------------------------------------------


class _Feeder:
    def __init__(self, tracker: SpeechEventTracker, start_ms: int = 10_000) -> None:
        self.tracker = tracker
        self.t = start_ms

    def feed(self, prob: float, duration_ms: int, rms: float = 0.1) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for _ in range(max(1, duration_ms // FRAME_MS)):
            self.t += FRAME_MS
            events += self.tracker.update(
                prob, rms, wall_ms=1_000_000 + self.t, stream_ms=self.t, mono_ms=self.t
            )
        return events


def _tracker(**kw: Any) -> SpeechEventTracker:
    return SpeechEventTracker(CAM, **kw)


def test_tracker_ignores_short_noise():
    f = _Feeder(_tracker())
    assert f.feed(0.9, 400) == []  # < 600 ms
    assert f.feed(0.05, 3000) == []
    assert not f.tracker.active and f.tracker.event_id == 0


def test_tracker_enter_moving_leave_lifecycle():
    f = _Feeder(_tracker(heartbeat_interval_ms=5_000))
    events = f.feed(0.9, 700)
    assert [e["alrmSpeak"] for e in events] == ["enter"]
    enter = events[0]
    _assert_protect_payload(enter, "enter")
    # Enter is backdated by min_speech_ms so Protect's window covers the utterance start
    # 19 frames x 32 ms = 608 ms >= min_speech_ms -> enter at t=10608, backdated by 600 ms
    enter_at = 10_000 + 19 * FRAME_MS
    assert enter["clockMonotonic"] == enter_at - 600
    assert enter["clockStream"] == enter_at - 600
    assert enter["clockWall"] == 1_000_000 + enter_at - 600
    assert enter["eventId"] == 1

    events = f.feed(0.9, 11_000)
    assert [e["alrmSpeak"] for e in events] == ["moving", "moving"]
    for e in events:
        _assert_protect_payload(e, "moving")
        assert e["eventId"] == 1

    events = f.feed(0.02, 1_500)
    assert events == []  # still within hangover
    events = f.feed(0.02, 1_000)
    assert [e["alrmSpeak"] for e in events] == ["leave"]
    _assert_protect_payload(events[0], "leave")
    assert events[0]["eventId"] == 1
    assert not f.tracker.active


def test_tracker_short_pause_bridges_single_event():
    f = _Feeder(_tracker())
    assert [e["alrmSpeak"] for e in f.feed(0.9, 800)] == ["enter"]
    assert f.feed(0.1, 1_200) == []  # pause < hangover
    assert f.feed(0.9, 2_000) == []  # same event continues
    # Hysteresis: probability above threshold-0.15 keeps it alive
    assert f.feed(0.45, 3_000) == []
    leave = f.feed(0.0, 2_100)
    assert [e["alrmSpeak"] for e in leave] == ["leave"] and leave[0]["eventId"] == 1
    assert f.tracker.events_started == 1


def test_tracker_max_event_and_cooldown():
    f = _Feeder(_tracker(max_event_seconds=5.0, cooldown_ms=1_000, heartbeat_interval_ms=60_000))
    events = f.feed(0.95, 6_000)
    assert [e["alrmSpeak"] for e in events] == ["enter", "leave"]
    assert events[1]["eventId"] == 1
    # Within cooldown, continued speech cannot start a new event
    assert f.feed(0.95, 900) == []
    # After cooldown, sustained speech starts event 2
    events = f.feed(0.95, 800)
    assert [e["alrmSpeak"] for e in events] == ["enter"]
    assert events[0]["eventId"] == 2


def test_tracker_flush_leave_only_when_active():
    tracker = _tracker()
    assert tracker.flush_leave(1, 1, 1) is None
    f = _Feeder(tracker)
    f.feed(0.9, 700)
    assert tracker.active
    leave = tracker.flush_leave(2_000_000, 50_000, f.t)
    assert leave is not None
    _assert_protect_payload(leave, "leave")
    assert leave["clockWall"] == 2_000_000
    assert not tracker.active
    assert tracker.flush_leave(1, 1, 1) is None


# --------------------------------------------------------------------------------------------
# SileroVadDetector
# --------------------------------------------------------------------------------------------


class _Input:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    """Echoes state+1 and records inputs to verify context/state propagation."""

    def __init__(self) -> None:
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[_Input]:
        return [_Input("input"), _Input("state"), _Input("sr")]

    def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append({k: np.array(v, copy=True) for k, v in feeds.items()})
        prob = float(np.abs(feeds["input"][0, CONTEXT_SAMPLES:]).mean() > 0.1)
        return [np.array([[prob]], dtype=np.float32), feeds["state"] + 1.0]


def _write_model(dir_: Path, data: bytes = b"fake-onnx-model") -> str:
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / "silero_vad.onnx").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_ensure_model_sha256_verification_and_atomic_download(tmp_path: Path, monkeypatch):
    good = b"good-model-bytes"
    good_sha = hashlib.sha256(good).hexdigest()
    model_dir = tmp_path / "vad"

    # Corrupted cached file + no auto-download -> deleted and refused
    _write_model(model_dir, b"corrupted")
    with pytest.raises(FileNotFoundError):
        ensure_silero_vad_model(model_dir, auto_download=False, sha256=good_sha)
    assert not (model_dir / "silero_vad.onnx").exists()

    # Download that yields the wrong bytes -> RuntimeError, nothing left behind
    def bad_download(_url: str, dest: Path) -> None:
        dest.write_bytes(b"tampered")

    monkeypatch.setattr(audio_mod, "_download", bad_download)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_silero_vad_model(model_dir, auto_download=True, sha256=good_sha)
    assert sorted(p.name for p in model_dir.iterdir()) == []

    # Good download lands atomically via .part -> rename
    seen: list[Path] = []

    def good_download(url: str, dest: Path) -> None:
        assert url == audio_mod.SILERO_VAD_URL
        assert dest.name.endswith(".part")
        seen.append(dest)
        dest.write_bytes(good)

    monkeypatch.setattr(audio_mod, "_download", good_download)
    path = ensure_silero_vad_model(model_dir, auto_download=True, sha256=good_sha)
    assert path.read_bytes() == good and seen and not seen[0].exists()
    # Cached + verified: no re-download
    monkeypatch.setattr(audio_mod, "_download", bad_download)
    assert ensure_silero_vad_model(model_dir, auto_download=True, sha256=good_sha) == path


def test_pinned_model_constants():
    assert len(audio_mod.SILERO_VAD_COMMIT) == 40
    assert audio_mod.SILERO_VAD_COMMIT in audio_mod.SILERO_VAD_URL
    assert audio_mod.SILERO_VAD_URL.startswith("https://raw.githubusercontent.com/snakers4/silero-vad/")
    assert len(SILERO_VAD_SHA256) == 64


async def test_detector_rejects_mismatched_model_and_is_lazy(tmp_path: Path):
    model_dir = tmp_path / "vad"
    _write_model(model_dir, b"wrong")
    created: list[Path] = []
    det = SileroVadDetector(
        model_dir=model_dir,
        auto_download=False,
        sha256="0" * 64,
        session_factory=lambda p: created.append(p) or _FakeSession(),
    )
    assert not det.ready
    with pytest.raises(FileNotFoundError):
        await det.prepare()
    assert created == [] and det.last_error


async def test_detector_state_and_context_propagation(tmp_path: Path):
    model_dir = tmp_path / "vad"
    sha = _write_model(model_dir)
    session = _FakeSession()
    det = SileroVadDetector(
        model_dir=model_dir, auto_download=False, sha256=sha, session_factory=lambda _p: session
    )
    await det.prepare()
    await det.prepare()  # idempotent
    assert det.ready

    stream_a = SileroVadStreamState()
    stream_b = SileroVadStreamState()
    loud = np.full(WINDOW_SAMPLES * 2 + 100, 0.5, dtype=np.float32)
    probs, rms = await det.process(stream_a, loud)
    assert probs.tolist() == [1.0, 1.0]
    assert rms.shape == (2,) and rms[0] == pytest.approx(0.5)
    assert len(stream_a.pending) == 100
    # Every call is [1, 576] float32 + [2,1,128] state + int64 sr scalar
    for call in session.calls:
        assert call["input"].shape == (1, WINDOW_SAMPLES + CONTEXT_SAMPLES)
        assert call["input"].dtype == np.float32
        assert call["state"].shape == (2, 1, 128)
        assert call["sr"].dtype == np.int64 and int(call["sr"]) == 16000
    # Context carried: second frame's prefix == last 64 samples of first frame
    assert np.allclose(session.calls[1]["input"][0, :CONTEXT_SAMPLES], 0.5)
    assert np.all(session.calls[0]["input"][0, :CONTEXT_SAMPLES] == 0.0)
    assert float(stream_a.state.mean()) == 2.0  # two runs -> state+1 twice

    # Independent per-camera streams share the session but not RNN state
    quiet = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    probs_b, _ = await det.process(stream_b, quiet)
    assert probs_b.tolist() == [0.0]
    assert float(stream_b.state.mean()) == 1.0 and float(stream_a.state.mean()) == 2.0
    # Leftover samples complete a frame on the next call
    probs, _ = await det.process(stream_a, np.full(WINDOW_SAMPLES - 100, 0.5, dtype=np.float32))
    assert len(probs) == 1 and len(stream_a.pending) == 0
    assert det.frames_inferred == 4


def _real_model_dir() -> Path | None:
    raw = os.environ.get("KEYSTONE_TEST_SILERO_VAD_DIR", "")
    if not raw:
        return None
    path = Path(raw) / "silero_vad.onnx"
    if not path.is_file() or audio_mod._sha256_file(path) != SILERO_VAD_SHA256:
        return None
    return Path(raw)


@pytest.mark.skipif(_real_model_dir() is None, reason="set KEYSTONE_TEST_SILERO_VAD_DIR to a verified model")
async def test_real_silero_model_contract():
    det = SileroVadDetector(model_dir=_real_model_dir(), auto_download=False)  # type: ignore[arg-type]
    await det.prepare()
    stream = SileroVadStreamState()
    probs, _ = await det.process(stream, np.zeros(16_000, dtype=np.float32))
    assert len(probs) == 31 and float(probs.max()) < 0.1
    sr = 16_000
    t = np.arange(sr * 2) / sr
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voiced = sum(np.sin(k * phase) / k for k in range(1, 15))
    voiced = voiced * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) ** 2
    voiced = (0.3 * voiced / np.abs(voiced).max()).astype(np.float32)
    probs, _ = await det.process(stream, voiced)
    assert probs.dtype == np.float32 and np.all((probs >= 0) & (probs <= 1))


# --------------------------------------------------------------------------------------------
# AiPortService integration
# --------------------------------------------------------------------------------------------


class _FakeDetector:
    async def prepare(self) -> None:
        return None

    async def detect(
        self, image_bytes: bytes, *, confidence_threshold: float | None = None
    ) -> list[Detection]:
        return []


class _FakeVad:
    """Amplitude-gated stand-in for Silero (prob 1.0 when a 32 ms frame is loud)."""

    def __init__(self) -> None:
        self.prepared = 0

    async def prepare(self) -> None:
        self.prepared += 1

    async def process(self, stream: SileroVadStreamState, samples: np.ndarray):
        buf = np.concatenate([stream.pending, samples])
        n = len(buf) // WINDOW_SAMPLES
        stream.pending = buf[n * WINDOW_SAMPLES :]
        frames = buf[: n * WINDOW_SAMPLES].reshape(n, WINDOW_SAMPLES)
        rms = np.sqrt(np.mean(frames**2, axis=1)).astype(np.float32)
        return (rms > 0.05).astype(np.float32), rms

    def status(self) -> dict[str, Any]:
        return {"ready": self.prepared > 0}


FAKE_FFMPEG = """
import sys, time, struct, math
url = sys.argv[sys.argv.index("-i") + 1]
out = sys.stdout.buffer
if "-tag:v" in sys.argv:
    from keystone.aiport_flv import build_flv_tag
    out.write(b"FLV" + bytes([1, 5, 0, 0, 0, 9, 0, 0, 0, 0]))
    out.write(build_flv_tag(8, bytes.fromhex("af001190"), 0, extended=False))
    for ts in range(0, 60000, 20):
        out.write(build_flv_tag(9, bytes.fromhex("17010000000000000165"), ts, extended=False))
        out.write(build_flv_tag(8, bytes.fromhex("af0142"), ts, extended=False))
        out.flush()
        time.sleep(0.02)
    sys.exit(0)
if url == "pipe:0":
    source = sys.stdin.buffer
    assert source.read(13) == b"FLV" + bytes([1, 4, 0, 0, 0, 9, 0, 0, 0, 0])
    for expected in ("af001190", "af0142"):
        tag_header = source.read(11)
        assert tag_header[0] == 8
        assert source.read(int.from_bytes(tag_header[1:4], "big")).hex() == expected
        source.read(4)
    url = "speech-hold"
def write(seconds, amp):
    n = int(16000 * seconds)
    out.write(struct.pack("<%dh" % n, *[int(amp * 32767 * math.sin(i * 0.2)) for i in range(n)]))
    out.flush()
if "silent" in url:
    time.sleep(60)
elif "speech-hold" in url:
    write(0.3, 0.0); write(1.5, 0.6)
    while True:
        write(0.25, 0.6); time.sleep(0.05)
elif "speech-eof" in url:
    write(0.3, 0.0); write(1.2, 0.6); write(0.1, 0.0)
"""


class _FakeClassifier:
    """Deterministic YAMNet stand-in returning configured alarm scores per 0.975s window."""

    def __init__(self, scores_fn: Any = None, verify_fn: Any = None) -> None:
        self.prepared = 0
        self.calls = 0
        self.verify_calls = 0
        self.verify_windows: list[np.ndarray] = []
        self._scores_fn = scores_fn
        self._verify_fn = verify_fn

    async def prepare(self) -> None:
        self.prepared += 1

    async def process(self, stream: YamnetStreamState, samples: np.ndarray):
        windows = stream.push(samples)
        out: list[tuple[dict[str, float], float, int]] = []
        for win, trailing_ms in windows:
            self.calls += 1
            rms = float(np.sqrt(np.mean(win**2)))
            if self._scores_fn is not None:
                scores = dict(self._scores_fn(self.calls, win, rms))
            else:
                scores = {k: 0.0 for k in YAMNET_AUDIO_TYPES}
                if rms > 0.05:
                    scores["alrmBark"] = 0.85
            out.append((scores, rms, trailing_ms))
        return out

    async def verify_speech(
        self, waveform: np.ndarray, *, threshold: float = 0.20
    ) -> tuple[bool, float, str]:
        self.verify_calls += 1
        self.verify_windows.append(np.array(waveform, copy=True))
        if self._verify_fn is not None:
            return self._verify_fn(self.verify_calls, waveform, threshold)
        peak = float(np.max(np.abs(waveform))) if len(waveform) else 0.0
        return True, 0.90, f"peak={peak:.2f} top=Speech:0.90"

    def status(self) -> dict[str, Any]:
        return {"ready": self.prepared > 0, "windowsInferred": self.calls}


def _service(
    tmp_path: Path,
    *,
    vad_enabled: bool = True,
    alarms_enabled: bool = True,
    vad_yamnet_verify: bool = True,
    fake_vad: Any = None,
    fake_classifier: Any = None,
) -> AiPortService:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.audio_vad_enabled = vad_enabled
    cfg.aiport.audio_vad_yamnet_verify = vad_yamnet_verify
    cfg.aiport.audio_alarms_enabled = alarms_enabled
    script = tmp_path / "fake_ffmpeg.py"
    script.write_text(f"#!{sys.executable}\n{FAKE_FFMPEG}")
    script.chmod(0o755)
    cfg.ffmpeg_path = str(script)
    cfg.resolve_defaults()
    return AiPortService(
        cfg,
        expected_fingerprint="0" * 64,
        detector=_FakeDetector(),  # type: ignore[arg-type]
        audio_vad=fake_vad or _FakeVad(),  # type: ignore[arg-type]
        audio_classifier=fake_classifier or _FakeClassifier(),  # type: ignore[arg-type]
    )


def _capture(svc: AiPortService) -> list[tuple[str, dict[str, Any]]]:
    sent: list[tuple[str, dict[str, Any]]] = []

    async def fake_send(fn: str, payload: dict[str, Any] | None = None, **_kw: Any) -> int:
        sent.append((fn, dict(payload or {})))
        return len(sent)

    svc._send_msg = fake_send  # type: ignore[method-assign]
    return sent


def _audio(sent: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    return [p for fn, p in sent if fn == "EventSmartAudio"]


async def _wait_for(pred, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not pred():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.02)


def _settings(speak: Any = 0, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        f"enableAlrm{k}": 0
        for k in ("Smoke", "Cmonx", "Siren", "BabyCry", "Bark", "Burglar", "CarHorn", "GlassBreak")
    }
    payload.update(
        enableAlrmSpeak=speak, recordEventSpeak=0, recordEventSmoke=0, recordEventCmonx=0,
        sendPulse=0, deviceID=CAM,
    )
    payload.update(extra)
    return payload


def test_features_payload_advertises_all_9_audio_types(tmp_path: Path):
    svc = _service(tmp_path)
    on = svc._features_payload(has_audio=True)
    assert PROTECT_AUDIO_TYPES <= set(on["smartDetect"]) and on["mic"] is True
    assert {"person", "vehicle", "animal", "lineCrossing", "lineCrossingCounting"} <= set(on["smartDetect"])
    off = svc._features_payload(has_audio=False)
    assert not (PROTECT_AUDIO_TYPES & set(off["smartDetect"])) and off["mic"] is False

    # Disable speech only -> only the 8 YAMNet alarms advertised
    svc_alarms_only = _service(tmp_path, vad_enabled=False, alarms_enabled=True)
    ao = svc_alarms_only._features_payload(has_audio=True)
    assert "alrmSpeak" not in ao["smartDetect"] and ao["mic"] is True
    assert set(YAMNET_AUDIO_TYPES) <= set(ao["smartDetect"])

    # Disable alarms only -> only alrmSpeak advertised
    svc_speak_only = _service(tmp_path, vad_enabled=True, alarms_enabled=False)
    so = svc_speak_only._features_payload(has_audio=True)
    assert "alrmSpeak" in so["smartDetect"]
    assert not (set(YAMNET_AUDIO_TYPES) & set(so["smartDetect"]))

    # Disable both -> none advertised
    svc_none = _service(tmp_path, vad_enabled=False, alarms_enabled=False)
    none_f = svc_none._features_payload(has_audio=True)
    assert not (PROTECT_AUDIO_TYPES & set(none_f["smartDetect"])) and none_f["mic"] is True


@pytest.mark.parametrize(
    ("audio", "vad_enabled", "alarms_enabled", "expected_ready"),
    [
        (True, True, True, True),
        (True, True, False, True),
        (True, False, True, True),
        (False, True, True, False),
        (True, False, False, False),
    ],
)
async def test_aiport_status_is_audio_event_ready(
    tmp_path: Path, monkeypatch, audio, vad_enabled, alarms_enabled, expected_ready
):
    svc = _service(tmp_path, vad_enabled=vad_enabled, alarms_enabled=alarms_enabled)
    sent = _capture(svc)
    cam = PairedCameraState(device_id=CAM, stream_url="rtsp://x", audio=audio)
    svc._cameras[CAM] = cam
    real_sleep = asyncio.sleep
    monkeypatch.setattr(aiport_mod.asyncio, "sleep", lambda _s: real_sleep(0))
    svc.connected = True
    await svc._emit_camera_ready(cam)
    status = [p for fn, p in sent if fn == "EventAIPortStatus"]
    assert status and status[0]["isAudioEventReady"] is expected_ready
    flags = [p for fn, p in sent if fn == "EventFeatureFlagsUpdated"]
    assert flags
    assert ("alrmSpeak" in flags[0]["smartDetect"]) is (audio and vad_enabled)
    assert (set(YAMNET_AUDIO_TYPES) <= set(flags[0]["smartDetect"])) is (audio and alarms_enabled)


async def test_change_audio_events_settings_starts_and_stops_vad(tmp_path: Path):
    svc = _service(tmp_path)
    sent = _capture(svc)
    started: list[str] = []
    gate = asyncio.Event()

    async def fake_loop(cam: PairedCameraState) -> None:
        started.append(cam.device_id)
        await gate.wait()

    svc._audio_vad_camera_loop = fake_loop  # type: ignore[method-assign]
    cam = PairedCameraState(device_id=CAM, stream_url="rtsp://x", audio=True)
    svc._cameras[CAM] = cam

    # enableAlrmSpeak=0: nothing runs (zero ffmpeg / zero model load)
    reply = await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(0))
    assert reply["deviceID"] == CAM and cam.audio_vad_task is None and started == []

    for truthy in (1, True, "1"):
        reply = await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(truthy))
        assert reply == _settings(truthy)
        await asyncio.sleep(0)
        assert cam.audio_speak_enabled and cam.audio_vad_task is not None
    assert started == [CAM]  # not restarted while running
    assert svc.status()["pairedCameras"][0]["audioVadRunning"] is True

    # Open speech event, then Protect disables speech -> task stopped + leave flushed
    tracker = cam.audio_tracker
    assert tracker is not None
    _Feeder(tracker).feed(0.9, 700)
    assert tracker.active
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(None))
    assert cam.audio_vad_task is None and not cam.audio_speak_enabled
    leaves = _audio(sent)
    assert len(leaves) == 1
    _assert_protect_payload(leaves[0], "leave")
    status = svc.status()
    assert status["totalAudioEvents"] == 1 and status["audioVadEnabled"] is True
    assert status["pairedCameras"][0]["audioEventsEmitted"] == 1

    # Camera without audio, or audio_vad disabled: never starts
    cam.audio = False
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(1))
    assert cam.audio_vad_task is None
    cam.audio = True
    svc.config.aiport.audio_vad_enabled = False
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(1))
    assert cam.audio_vad_task is None
    # Unknown camera is acknowledged without side effects
    other = {**_settings(1), "deviceID": "112233445566"}
    assert await svc._dispatch_rpc("ChangeAudioEventsSettings", other) == other
    gate.set()


async def test_real_loop_emits_enter_and_flushes_leave_on_eof(tmp_path: Path):
    vad = _FakeVad()
    svc = _service(tmp_path, fake_vad=vad)
    sent = _capture(svc)
    cam = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-eof", audio=True)
    svc._cameras[CAM] = cam
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(1))
    await _wait_for(lambda: len(_audio(sent)) >= 2)
    events = _audio(sent)
    assert [e["alrmSpeak"] for e in events[:2]] == ["enter", "leave"]
    _assert_protect_payload(events[0], "enter")
    _assert_protect_payload(events[1], "leave")
    assert events[0]["eventId"] == events[1]["eventId"] == 1
    assert events[0]["clockWall"] <= events[1]["clockWall"]
    assert vad.prepared >= 1
    await svc._stop_camera_pipelines(cam)
    assert cam.audio_vad_task is None


async def test_unpair_reset_and_url_change_stop_vad_and_flush(tmp_path: Path, monkeypatch):
    svc = _service(tmp_path)
    sent = _capture(svc)

    async def no_ready(_dev_id: str) -> None:
        return None

    svc._emit_camera_ready = no_ready  # type: ignore[method-assign]
    started_urls: list[str] = []
    real_loop = svc._audio_vad_camera_loop

    async def tracking_loop(cam: PairedCameraState) -> None:
        started_urls.append(cam.stream_url)
        await real_loop(cam)

    svc._audio_vad_camera_loop = tracking_loop  # type: ignore[method-assign]
    # Keep the video analyzer out of this test: it is independent of the audio pipeline.
    monkeypatch.setattr(svc, "_ensure_analyzer", lambda cam: None)

    pair = {"deviceID": CAM, "streaming": True, "streamUrl": "rtsp://cam/speech-hold", "audio": True}
    await svc._dispatch_rpc("OnvifStreamControl", pair)
    cam = svc._cameras[CAM]
    assert cam.audio_vad_task is None  # Protect has not enabled alrmSpeak yet
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(1))
    await _wait_for(lambda: len(_audio(sent)) >= 1)
    assert _audio(sent)[0]["alrmSpeak"] == "enter"

    # RTSP URL change while speech is active: leave flushed, VAD restarted on the new URL
    await svc._dispatch_rpc("OnvifStreamControl", {**pair, "streamUrl": "rtsp://cam/speech-hold?v=2"})
    assert [e["alrmSpeak"] for e in _audio(sent)] == ["enter", "leave"]
    await _wait_for(lambda: len(started_urls) == 2)
    assert started_urls[-1].endswith("?v=2") and cam.audio_speak_enabled
    await _wait_for(lambda: len(_audio(sent)) >= 3)
    assert _audio(sent)[2]["alrmSpeak"] == "enter" and _audio(sent)[2]["eventId"] == 2

    # Unpair: stops VAD and flushes leave
    await svc._dispatch_rpc("OnvifStreamControl", {"deviceID": CAM, "streaming": False})
    assert cam.audio_vad_task is None and CAM not in svc._cameras
    assert [e["alrmSpeak"] for e in _audio(sent)][-1] == "leave"
    assert _audio(sent)[-1]["eventId"] == 2

    # Re-pair, enable, then ResetAIPortStreams
    await svc._dispatch_rpc("OnvifStreamControl", pair)
    cam = svc._cameras[CAM]
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(1))
    n_before = len(_audio(sent))
    await _wait_for(lambda: len(_audio(sent)) > n_before)
    task = cam.audio_vad_task
    await svc._dispatch_rpc("ResetAIPortStreams", {})
    assert task is not None and task.done() and cam.audio_vad_task is None
    assert _audio(sent)[-1]["alrmSpeak"] == "leave"
    assert svc._cameras == {}

    # Re-pair with audio=False: no VAD even though Protect previously enabled it
    await svc._dispatch_rpc("OnvifStreamControl", {**pair, "audio": False})
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(1))
    assert svc._cameras[CAM].audio_vad_task is None
    await svc.stop()


async def test_silent_audio_backs_off_without_affecting_video(tmp_path: Path, monkeypatch, caplog):
    monkeypatch.setattr(aiport_mod, "AUDIO_VAD_FIRST_READ_TIMEOUT", 0.3)
    monkeypatch.setattr(aiport_mod, "AUDIO_VAD_SILENT_BACKOFFS", (0.05, 0.1))
    svc = _service(tmp_path)
    sent = _capture(svc)
    spawned: list[int] = []
    real_exec = asyncio.create_subprocess_exec

    async def counting_exec(*args: Any, **kw: Any):
        proc = await real_exec(*args, **kw)
        spawned.append(proc.pid)
        return proc

    monkeypatch.setattr(aiport_mod.asyncio, "create_subprocess_exec", counting_exec)
    cam = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/silent", audio=True)
    video_gate = asyncio.Event()
    cam.analyzer_task = asyncio.create_task(video_gate.wait())
    svc._cameras[CAM] = cam
    caplog.set_level("DEBUG", logger="keystone.aiport")
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(1))
    await _wait_for(lambda: len(spawned) >= 3, timeout=10)
    assert cam.audio_vad_task is not None and not cam.audio_vad_task.done()
    assert not cam.analyzer_task.done()
    assert _audio(sent) == []
    info = [r for r in caplog.records if "no audio" in r.getMessage() and r.levelname == "INFO"]
    assert len(info) == 1  # logged once at INFO, then DEBUG
    await svc._stop_camera_pipelines(cam)
    assert cam.audio_vad_task is None
    for pid in spawned:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


async def test_service_construction_does_not_load_vad_model(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    assert isinstance(svc.audio_vad, SileroVadDetector)
    assert not svc.audio_vad.ready
    assert svc.audio_vad.model_dir == Path(cfg.aiport.audio_vad_model_dir)
    assert not svc.audio_vad.model_dir.exists()


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------


def test_config_defaults_and_env_overrides(tmp_path: Path, monkeypatch):
    cfg = Config(state_dir=tmp_path / "state").resolve_defaults()
    ap = cfg.aiport
    assert ap.audio_vad_enabled is True and ap.audio_vad_auto_download is True
    assert ap.audio_vad_threads == 1 and ap.audio_vad_threshold == 0.55
    assert (ap.audio_vad_min_speech_ms, ap.audio_vad_hangover_ms) == (600, 2000)
    assert ap.audio_vad_max_event_seconds == 90.0
    assert ap.audio_vad_min_dbfs == -45.0
    assert ap.audio_vad_yamnet_verify is True
    assert ap.audio_vad_yamnet_threshold == 0.20
    assert ap.audio_vad_model_dir == str(cfg.state_dir / "models" / "silero-vad")

    monkeypatch.setenv(env_var("STATE_DIR"), str(tmp_path / "s2"))
    env = {
        "AIPORT_AUDIO_VAD_ENABLED": "false",
        "AIPORT_AUDIO_VAD_MODEL_DIR": str(tmp_path / "vadmodels"),
        "AIPORT_AUDIO_VAD_AUTO_DOWNLOAD": "0",
        "AIPORT_AUDIO_VAD_THREADS": "2",
        "AIPORT_AUDIO_VAD_THRESHOLD": "0.7",
        "AIPORT_AUDIO_VAD_MIN_SPEECH_MS": "400",
        "AIPORT_AUDIO_VAD_HANGOVER_MS": "1500",
        "AIPORT_AUDIO_VAD_MAX_EVENT_SECONDS": "45",
        "AIPORT_AUDIO_VAD_MIN_DBFS": "-50.5",
        "AIPORT_AUDIO_VAD_YAMNET_VERIFY": "false",
        "AIPORT_AUDIO_VAD_YAMNET_THRESHOLD": "0.35",
    }
    for key, val in env.items():
        monkeypatch.setenv(env_var(key), val)
    cfg = load_config(None)
    ap = cfg.aiport
    assert ap.audio_vad_enabled is False and ap.audio_vad_auto_download is False
    assert ap.audio_vad_model_dir == str(tmp_path / "vadmodels")
    assert (ap.audio_vad_threads, ap.audio_vad_threshold) == (2, 0.7)
    assert (ap.audio_vad_min_speech_ms, ap.audio_vad_hangover_ms) == (400, 1500)
    assert ap.audio_vad_max_event_seconds == 45.0
    assert ap.audio_vad_min_dbfs == -50.5
    assert ap.audio_vad_yamnet_verify is False
    assert ap.audio_vad_yamnet_threshold == 0.35


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("audio_vad_threads", 0),
        ("audio_vad_threshold", 1.5),
        ("audio_vad_threshold", 0.0),
        ("audio_vad_min_speech_ms", 10),
        ("audio_vad_hangover_ms", 50),
        ("audio_vad_max_event_seconds", 1.0),
        ("audio_vad_min_dbfs", -95.0),
        ("audio_vad_min_dbfs", 1.0),
        ("audio_vad_yamnet_threshold", 0.01),
        ("audio_vad_yamnet_threshold", 0.99),
    ],
)
def test_config_rejects_out_of_range_audio_vad(tmp_path: Path, field: str, value: Any):
    cfg = Config(state_dir=tmp_path / "state")
    setattr(cfg.aiport, field, value)
    with pytest.raises(ValueError, match=field):
        cfg.resolve_defaults()


def test_config_coerces_yaml_strings(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.audio_vad_enabled = "off"  # type: ignore[assignment]
    cfg.aiport.audio_vad_threshold = "0.6"  # type: ignore[assignment]
    cfg.resolve_defaults()
    assert cfg.aiport.audio_vad_enabled is False and cfg.aiport.audio_vad_threshold == 0.6



# --------------------------------------------------------------------------------------------
# Full 9-class Smart Audio: wire contract, settings parsing, YAMNet mapping & multi-alarm FSM
# --------------------------------------------------------------------------------------------


def _assert_full_9_key_payload(
    p: dict[str, Any], expected: dict[str, str], *, should_close: bool | None = None
) -> None:
    """Validate Protect 7.4.112 EventSmartAudio schema and onAudioAlarm termination contract."""
    assert REQUIRED_KEYS <= set(p)
    assert p["deviceID"] == CAM
    assert p["clockStreamRate"] == 1000
    assert isinstance(p["eventId"], int) and p["eventId"] >= 1
    assert isinstance(p["leveldB"], float) and -90.0 <= p["leveldB"] <= 0.0
    assert 0 <= p["levels"] <= 100
    for key in PROTECT_AUDIO_TYPES:
        want = expected.get(key, "none")
        assert p[key] == want, f"{key}: expected {want!r}, got {p[key]!r}"
    closes = all(p[k] in {"leave", "none"} for k in PROTECT_AUDIO_TYPES)
    if should_close is not None:
        assert closes is should_close


def test_parse_audio_events_settings_all_9_keys():
    assert set(AUDIO_SETTINGS_KEY_MAP.values()) == PROTECT_AUDIO_TYPES
    assert parse_audio_events_settings({}) == set()
    all_on = {k: 1 for k in AUDIO_SETTINGS_KEY_MAP}
    assert parse_audio_events_settings(all_on) == PROTECT_AUDIO_TYPES
    mixed = {
        "enableAlrmSpeak": "0",
        "enableAlrmBark": 1,
        "enableAlrmBabyCry": True,
        "enableAlrmSmoke": "true",
        "enableAlrmCmonx": None,
        "enableAlrmBurglar": 0,
        "enableAlrmCarHorn": "1",
        "enableAlrmGlassBreak": "yes",
        "enableAlrmSiren": False,
    }
    assert parse_audio_events_settings(mixed) == {
        "alrmBark",
        "alrmBabyCry",
        "alrmSmoke",
        "alrmCarHorn",
        "alrmGlassBreak",
    }


def test_build_smart_audio_payload_multi_states():
    p = build_smart_audio_payload(
        device_id=CAM,
        event_id=4,
        clock_wall=1_700_000_000_000,
        clock_stream=12_000,
        clock_monotonic=12_000,
        level_db=-18.0,
        states={"alrmSpeak": "leave", "alrmBark": "moving"},
    )
    _assert_full_9_key_payload(p, {"alrmSpeak": "leave", "alrmBark": "moving"}, should_close=False)
    with pytest.raises(ValueError, match="unknown Protect audio type"):
        build_smart_audio_payload(
            device_id=CAM, event_id=1, clock_wall=1, clock_stream=1, clock_monotonic=1,
            level_db=-10.0, states={"alrmBogus": "enter"},
        )
    with pytest.raises(ValueError, match="state for alrmBark"):
        build_smart_audio_payload(
            device_id=CAM, event_id=1, clock_wall=1, clock_stream=1, clock_monotonic=1,
            level_db=-10.0, states={"alrmBark": "active"},
        )


def _scores(by_index: Mapping[int, float]) -> np.ndarray:
    arr = np.zeros(YAMNET_NUM_CLASSES, dtype=np.float32)
    for idx, val in by_index.items():
        arr[idx] = float(val)
    return arr


def test_score_yamnet_alarms_maps_all_8_classes_and_guards():
    # alrmBark: Bark (70) + light Dog (69) corroboration, but Dog alone or cough/speech confounder must not trigger
    dog_only = score_yamnet_alarms(_scores({AUDIOSET_DOG: 0.90, AUDIOSET_BARK: 0.04}))
    assert dog_only["alrmBark"] == pytest.approx(0.04)
    bark_corrob = score_yamnet_alarms(_scores({AUDIOSET_DOG: 0.60, AUDIOSET_BARK: 0.40}))
    assert bark_corrob["alrmBark"] == pytest.approx(0.49)
    cough_false_bark = score_yamnet_alarms(_scores({AUDIOSET_BARK: 0.45, AUDIOSET_COUGH: 0.70}))
    assert cough_false_bark["alrmBark"] == 0.0
    thump_false_bark = score_yamnet_alarms(_scores({AUDIOSET_BARK: 0.42, AUDIOSET_THUMP: 0.55}))
    assert thump_false_bark["alrmBark"] == 0.0
    loud_real_bark_over_speech = score_yamnet_alarms(
        _scores({AUDIOSET_BARK: 0.72, AUDIOSET_SPEECH: 0.80})
    )
    assert loud_real_bark_over_speech["alrmBark"] == pytest.approx(0.72)

    # alrmBabyCry: Baby cry (20), suppressed when adult speech/laughter dominates
    baby = score_yamnet_alarms(_scores({AUDIOSET_BABY_CRY: 0.72}))
    assert baby["alrmBabyCry"] == pytest.approx(0.72)
    laugh_false_cry = score_yamnet_alarms(
        _scores({AUDIOSET_BABY_CRY: 0.45, AUDIOSET_LAUGHTER: 0.70})
    )
    assert laugh_false_cry["alrmBabyCry"] == 0.0

    # alrmSmoke: Smoke detector (393) and Fire alarm (394), suppressed when microwave dominates
    smoke = score_yamnet_alarms(_scores({AUDIOSET_SMOKE_ALARM: 0.80, AUDIOSET_BEEP: 0.25}))
    assert smoke["alrmSmoke"] == pytest.approx(0.80)
    assert smoke["alrmCmonx"] == 0.0  # prefer alrmSmoke when stronger on same window
    fire = score_yamnet_alarms(_scores({AUDIOSET_FIRE_ALARM: 0.65}))
    assert fire["alrmSmoke"] == pytest.approx(0.65)
    microwave_smoke = score_yamnet_alarms(
        _scores({AUDIOSET_SMOKE_ALARM: 0.45, AUDIOSET_MICROWAVE: 0.65})
    )
    assert microwave_smoke["alrmSmoke"] == 0.0
    # Suppressing smoke under music must not unmask alrmCmonx via generic Alarm
    music_suppressed_smoke = score_yamnet_alarms(
        _scores(
            {
                AUDIOSET_SMOKE_ALARM: 0.64,
                AUDIOSET_ALARM: 0.64,
                AUDIOSET_BEEP: 0.62,
                AUDIOSET_MUSIC: 0.80,
            }
        )
    )
    assert music_suppressed_smoke["alrmSmoke"] == 0.0
    assert music_suppressed_smoke["alrmCmonx"] == 0.0

    # alrmCmonx: brief microwave beep stays below conservative 0.65 threshold; strong CO/alarm beep passes
    microwave = score_yamnet_alarms(_scores({AUDIOSET_BEEP: 0.70}))
    assert microwave["alrmCmonx"] < 0.65
    microwave_dom = score_yamnet_alarms(
        _scores({AUDIOSET_BEEP: 0.60, AUDIOSET_ALARM: 0.50, AUDIOSET_MICROWAVE: 0.75})
    )
    assert microwave_dom["alrmCmonx"] == 0.0
    co_beep = score_yamnet_alarms(_scores({AUDIOSET_BEEP: 0.78, AUDIOSET_SMOKE_ALARM: 0.45}))
    assert co_beep["alrmCmonx"] >= 0.65
    co_both_strong = score_yamnet_alarms(_scores({AUDIOSET_BEEP: 0.72, AUDIOSET_SMOKE_ALARM: 0.80}))
    assert co_both_strong["alrmSmoke"] == pytest.approx(0.80)
    assert co_both_strong["alrmCmonx"] >= 0.65

    # alrmSiren: all 5 siren classes; suppressed when kitchen appliances/music dominate
    for idx in (
        AUDIOSET_POLICE_SIREN,
        AUDIOSET_AMBULANCE_SIREN,
        AUDIOSET_FIRE_ENGINE_SIREN,
        AUDIOSET_SIREN,
        AUDIOSET_CIVIL_SIREN,
    ):
        res = score_yamnet_alarms(_scores({idx: 0.68}))
        assert res["alrmSiren"] == pytest.approx(0.68)
    blender_siren = score_yamnet_alarms(_scores({AUDIOSET_SIREN: 0.48, AUDIOSET_BLENDER: 0.70}))
    assert blender_siren["alrmSiren"] == 0.0
    vacuum_siren = score_yamnet_alarms(_scores({AUDIOSET_SIREN: 0.42, AUDIOSET_VACUUM: 0.60}))
    assert vacuum_siren["alrmSiren"] == 0.0
    music_siren = score_yamnet_alarms(_scores({AUDIOSET_SIREN: 0.45, AUDIOSET_MUSIC: 0.80}))
    assert music_siren["alrmSiren"] == 0.0

    # alrmBurglar: Car alarm (304) and Alarm (382), suppressed when dominated by smoke, siren, or microwave
    car_alrm = score_yamnet_alarms(_scores({AUDIOSET_CAR_ALARM: 0.74}))
    assert car_alrm["alrmBurglar"] == pytest.approx(0.74)
    generic_alrm = score_yamnet_alarms(_scores({AUDIOSET_ALARM: 0.62}))
    assert generic_alrm["alrmBurglar"] == pytest.approx(0.62)
    smoke_dom = score_yamnet_alarms(_scores({AUDIOSET_SMOKE_ALARM: 0.75, AUDIOSET_ALARM: 0.55}))
    assert smoke_dom["alrmSmoke"] == pytest.approx(0.75)
    assert smoke_dom["alrmBurglar"] == 0.0
    siren_dom = score_yamnet_alarms(_scores({AUDIOSET_SIREN: 0.70, AUDIOSET_ALARM: 0.60}))
    assert siren_dom["alrmSiren"] == pytest.approx(0.70)
    assert siren_dom["alrmBurglar"] == 0.0
    microwave_alrm = score_yamnet_alarms(_scores({AUDIOSET_ALARM: 0.50, AUDIOSET_MICROWAVE: 0.65}))
    assert microwave_alrm["alrmBurglar"] == 0.0
    # Suppressing siren under blender/music must not unmask weaker generic Alarm or Car alarm
    blender_suppressed_siren = score_yamnet_alarms(
        _scores({AUDIOSET_BLENDER: 0.80, AUDIOSET_SIREN: 0.60, AUDIOSET_ALARM: 0.55})
    )
    assert blender_suppressed_siren["alrmSiren"] == 0.0
    assert blender_suppressed_siren["alrmBurglar"] == 0.0
    music_suppressed_siren = score_yamnet_alarms(
        _scores({AUDIOSET_MUSIC: 0.70, AUDIOSET_SIREN: 0.60, AUDIOSET_CAR_ALARM: 0.55})
    )
    assert music_suppressed_siren["alrmSiren"] == 0.0
    assert music_suppressed_siren["alrmBurglar"] == 0.0

    # alrmCarHorn: Vehicle horn (302) and Air horn (312)
    assert score_yamnet_alarms(_scores({AUDIOSET_VEHICLE_HORN: 0.61}))[
        "alrmCarHorn"
    ] == pytest.approx(0.61)
    assert score_yamnet_alarms(_scores({AUDIOSET_AIR_HORN: 0.73}))[
        "alrmCarHorn"
    ] == pytest.approx(0.73)

    # alrmGlassBreak: quiet shatter, Glass-alone mug/counter impacts, and kitchen dish/clink/sink
    # confounders are rejected; genuine loud shatter or Glass + Breaking/Smash passes monotonically.
    quiet_shatter = score_yamnet_alarms(
        _scores({AUDIOSET_SHATTER: 0.70, AUDIOSET_GLASS: 0.50}), rms=0.002, peak=0.01
    )
    assert quiet_shatter["alrmGlassBreak"] == 0.0
    loud_mug_on_counter = score_yamnet_alarms(
        _scores({AUDIOSET_GLASS: 0.85, AUDIOSET_SHATTER: 0.05}), rms=0.12, peak=0.65
    )
    assert loud_mug_on_counter["alrmGlassBreak"] == 0.0
    kitchen_dishes_clatter = score_yamnet_alarms(
        _scores(
            {
                AUDIOSET_GLASS: 0.75,
                AUDIOSET_SHATTER: 0.38,
                AUDIOSET_DISHES: 0.55,
                AUDIOSET_CUTLERY: 0.40,
            }
        ),
        rms=0.10,
        peak=0.50,
    )
    assert kitchen_dishes_clatter["alrmGlassBreak"] == 0.0
    clinking_glasses = score_yamnet_alarms(
        _scores(
            {
                AUDIOSET_GLASS: 0.85,
                AUDIOSET_CHINK_CLINK: 0.70,
                AUDIOSET_SHATTER: 0.25,
                AUDIOSET_BREAKING: 0.30,
            }
        ),
        rms=0.08,
        peak=0.45,
    )
    assert clinking_glasses["alrmGlassBreak"] == 0.0
    sink_splash = score_yamnet_alarms(
        _scores({AUDIOSET_SHATTER: 0.38, AUDIOSET_WATER_TAP: 0.60, AUDIOSET_SINK: 0.50}),
        rms=0.07,
        peak=0.30,
    )
    assert sink_splash["alrmGlassBreak"] == 0.0
    speech_clink = score_yamnet_alarms(
        _scores({AUDIOSET_SPEECH: 0.80, AUDIOSET_SHATTER: 0.40, AUDIOSET_GLASS: 0.60}),
        rms=0.08,
        peak=0.40,
    )
    assert speech_clink["alrmGlassBreak"] == 0.0

    # Genuine window shatter & loud glass breaking pass default 0.55 threshold
    shatter = score_yamnet_alarms(_scores({AUDIOSET_SHATTER: 0.62}), rms=0.05, peak=0.30)
    assert shatter["alrmGlassBreak"] >= 0.60
    glass_breaking_combo = score_yamnet_alarms(
        _scores({AUDIOSET_GLASS: 0.65, AUDIOSET_SHATTER: 0.30, AUDIOSET_BREAKING: 0.55}),
        rms=0.08,
        peak=0.45,
    )
    assert glass_breaking_combo["alrmGlassBreak"] >= 0.55
    glass_broken_in_kitchen = score_yamnet_alarms(
        _scores(
            {
                AUDIOSET_SHATTER: 0.80,
                AUDIOSET_BREAKING: 0.60,
                AUDIOSET_GLASS: 0.70,
                AUDIOSET_DISHES: 0.30,
            }
        ),
        rms=0.15,
        peak=0.75,
    )
    assert glass_broken_in_kitchen["alrmGlassBreak"] >= 0.55

    # Monotonicity across internal shatter thresholds (0.20 and 0.35)
    vals = [
        score_yamnet_alarms(
            _scores({AUDIOSET_GLASS: 0.65, AUDIOSET_SMASH_CRASH: 0.50, AUDIOSET_SHATTER: s}),
            rms=0.08,
            peak=0.45,
        )["alrmGlassBreak"]
        for s in (0.19, 0.21, 0.34, 0.36, 0.60)
    ]
    assert vals == sorted(vals) and vals[-1] >= 0.60

    with pytest.raises(ValueError, match="Expected 521"):
        score_yamnet_alarms(np.zeros(10, dtype=np.float32))


@pytest.mark.parametrize("alarm_type", list(YAMNET_AUDIO_TYPES))
def test_audio_event_tracker_lifecycle_for_all_8_yamnet_alarms(alarm_type: str):
    tracker = AudioEventTracker(
        CAM, alarm_hangover_ms=2000, alarm_cooldown_ms=3000, heartbeat_interval_ms=60_000
    )
    rule = tracker.rules[alarm_type]
    t = 10_000
    events: list[dict[str, Any]] = []

    # Feed min_windows - 1 high scores -> must NOT trigger yet
    for _ in range(rule.min_windows - 1):
        t += 480
        events += tracker.update_alarms(
            {alarm_type: 0.90}, 0.2, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
        )
    assert events == [] and not tracker.active

    # Next high window crosses debounce -> enter
    t += 480
    events = tracker.update_alarms(
        {alarm_type: 0.90}, 0.2, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
    )
    assert len(events) == 1
    _assert_full_9_key_payload(events[0], {alarm_type: "enter"}, should_close=False)
    assert tracker.active_alarms == frozenset({alarm_type})
    assert tracker.events_by_type == {alarm_type: 1}

    # Quiet windows until hangover expires -> leave closes event cleanly
    leaves: list[dict[str, Any]] = []
    for _ in range(15):
        t += 480
        leaves += tracker.update_alarms(
            {alarm_type: 0.0}, 0.01, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
        )
        if leaves:
            break
    assert len(leaves) == 1
    _assert_full_9_key_payload(leaves[0], {alarm_type: "leave"}, should_close=True)
    assert leaves[0]["eventId"] == events[0]["eventId"] == 1
    assert not tracker.active


def test_audio_event_tracker_cmonx_requires_sustained_confirmation():
    tracker = AudioEventTracker(CAM)
    t = 5_000
    # 3 consecutive windows of high CO score (e.g. short appliance beeps) must not trigger
    for _ in range(3):
        t += 480
        assert (
            tracker.update_alarms(
                {"alrmCmonx": 0.85}, 0.2, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
            )
            == []
        )
    # 4th consecutive window confirms sustained CO pattern
    t += 480
    ev = tracker.update_alarms(
        {"alrmCmonx": 0.85}, 0.2, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
    )
    assert len(ev) == 1
    _assert_full_9_key_payload(ev[0], {"alrmCmonx": "enter"}, should_close=False)


def test_audio_event_tracker_overlapping_alarms_and_protect_termination():
    """alrmBark enters while alrmSpeak is active; alrmSpeak leaves while alrmBark keeps event open."""
    tracker = AudioEventTracker(
        CAM,
        speak_min_speech_ms=320,
        speak_hangover_ms=1000,
        alarm_hangover_ms=1500,
        alarm_cooldown_ms=2000,
        heartbeat_interval_ms=60_000,
    )
    t = 10_000
    emitted: list[dict[str, Any]] = []

    # 1. Speech enters -> eventId=1
    for _ in range(12):
        t += FRAME_MS
        emitted += tracker.update_speech(0.9, 0.2, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t)
    assert len(emitted) == 1
    _assert_full_9_key_payload(emitted[0], {"alrmSpeak": "enter"}, should_close=False)
    assert emitted[0]["eventId"] == 1

    # 2. Dog barks while speech is active -> alrmBark=enter, alrmSpeak=moving, same eventId
    for _ in range(tracker.rules["alrmBark"].min_windows - 1):
        t += 480
        assert (
            tracker.update_alarms(
                {"alrmBark": 0.8}, 0.3, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
            )
            == []
        )
    t += 480
    bark_enter = tracker.update_alarms(
        {"alrmBark": 0.8}, 0.3, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
    )
    assert len(bark_enter) == 1
    _assert_full_9_key_payload(
        bark_enter[0], {"alrmSpeak": "moving", "alrmBark": "enter"}, should_close=False
    )
    assert bark_enter[0]["eventId"] == 1
    assert bark_enter[0]["clockMonotonic"] >= emitted[0]["clockMonotonic"]

    # 3. Speech stops and exceeds hangover while alrmBark is still active -> MUST NOT close Protect event!
    speak_leave: list[dict[str, Any]] = []
    for _ in range(40):
        t += FRAME_MS
        speak_leave += tracker.update_speech(
            0.02, 0.05, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
        )
        if speak_leave:
            break
    assert len(speak_leave) == 1
    _assert_full_9_key_payload(
        speak_leave[0], {"alrmSpeak": "leave", "alrmBark": "moving"}, should_close=False
    )
    assert speak_leave[0]["eventId"] == 1
    assert tracker.active_alarms == frozenset({"alrmBark"})

    # 4. Dog stops barking -> alrmBark leaves, all 9 keys now leave/none -> Protect closes event 1
    bark_leave: list[dict[str, Any]] = []
    for _ in range(10):
        t += 480
        bark_leave += tracker.update_alarms(
            {"alrmBark": 0.0}, 0.01, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
        )
        if bark_leave:
            break
    assert len(bark_leave) == 1
    _assert_full_9_key_payload(bark_leave[0], {"alrmBark": "leave"}, should_close=True)
    assert bark_leave[0]["eventId"] == 1
    assert not tracker.active

    # 5. Cooldown on alrmBark does not block alrmSiren, which opens eventId=2
    for _ in range(tracker.rules["alrmSiren"].min_windows - 1):
        t += 480
        assert (
            tracker.update_alarms(
                {"alrmBark": 0.9, "alrmSiren": 0.8}, 0.2, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
            )
            == []
        )
    t += 480
    siren_ev = tracker.update_alarms(
        {"alrmBark": 0.9, "alrmSiren": 0.8}, 0.2, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t
    )
    assert len(siren_ev) == 1
    _assert_full_9_key_payload(siren_ev[0], {"alrmSiren": "enter"}, should_close=False)
    assert siren_ev[0]["eventId"] == 2

    # 6. Selective flush_leave closes only requested type while keeping others active
    for _ in range(tracker.rules["alrmCarHorn"].min_windows):
        t += 480
        tracker.update_alarms({"alrmCarHorn": 0.9}, 0.2, wall_ms=1_000_000 + t, stream_ms=t, mono_ms=t)
    assert tracker.active_alarms == frozenset({"alrmSiren", "alrmCarHorn"})
    partial = tracker.flush_leave(1_000_000 + t, t, t, alarm_types={"alrmCarHorn"})
    assert partial is not None
    _assert_full_9_key_payload(
        partial, {"alrmSiren": "moving", "alrmCarHorn": "leave"}, should_close=False
    )
    final = tracker.flush_leave(1_000_000 + t + 100, t + 100, t + 100)
    assert final is not None
    _assert_full_9_key_payload(final, {"alrmSiren": "leave"}, should_close=True)
    assert not tracker.active


def test_audio_event_tracker_max_event_and_custom_rules():
    tracker = AudioEventTracker(
        CAM,
        rules={
            "alrmCarHorn": AlarmRule(
                threshold=0.4, neg_threshold=0.25, min_windows=1, hangover_ms=5000, max_event_ms=1000, cooldown_ms=1000
            )
        },
        heartbeat_interval_ms=60_000,
    )
    t = 10_000
    ev1 = tracker.update_alarms({"alrmCarHorn": 0.9}, 0.2, wall_ms=t, stream_ms=t, mono_ms=t)
    assert ev1 and ev1[0]["alrmCarHorn"] == "enter"
    t += 1200
    ev2 = tracker.update_alarms({"alrmCarHorn": 0.9}, 0.2, wall_ms=t, stream_ms=t, mono_ms=t)
    assert ev2 and ev2[0]["alrmCarHorn"] == "leave"
    assert not tracker.active


# --------------------------------------------------------------------------------------------
# YAMNet ONNX model download, sliding ring buffer & runtime contract
# --------------------------------------------------------------------------------------------


class _TensorSpec:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class _FakeYamnetSession:
    def __init__(
        self,
        *,
        input_rank: int = 1,
        active_idx: int = AUDIOSET_BARK,
        fixed_score: float | None = None,
    ) -> None:
        self.input_rank = input_rank
        self.active_idx = active_idx
        self.fixed_score = fixed_score
        self.calls: list[tuple[Any, dict[str, np.ndarray]]] = []

    def get_inputs(self) -> list[_TensorSpec]:
        shape: list[Any] = [1, "N"] if self.input_rank == 2 else ["N"]
        return [_TensorSpec("waveform", shape)]

    def get_outputs(self) -> list[_TensorSpec]:
        return [
            _TensorSpec("output_0", ["frames", YAMNET_NUM_CLASSES]),
            _TensorSpec("output_1", ["frames", 1024]),
            _TensorSpec("output_2", ["patches", 64]),
        ]

    def run(self, outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append((outputs, {k: np.array(v, copy=True) for k, v in feeds.items()}))
        wav = feeds["waveform"]
        assert wav.ndim == self.input_rank
        assert wav.dtype == np.float32
        assert float(np.abs(wav).max()) <= 1.0
        scores = np.zeros((1, YAMNET_NUM_CLASSES), dtype=np.float32)
        if self.fixed_score is not None:
            scores[0, self.active_idx] = self.fixed_score
        elif float(np.sqrt(np.mean(wav**2))) > 0.05:
            scores[0, self.active_idx] = 0.88
        return [scores]


def _write_yamnet_model(dir_: Path, data: bytes = b"fake-yamnet-onnx") -> str:
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / "yamnet.onnx").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_pinned_yamnet_constants():
    assert len(audio_mod.YAMNET_COMMIT) == 40
    assert audio_mod.YAMNET_COMMIT in audio_mod.YAMNET_URL
    assert audio_mod.YAMNET_URL.startswith("https://huggingface.co/audiomagic/yamnet-onnx/resolve/")
    assert len(YAMNET_SHA256) == 64
    assert audio_mod.YAMNET_SIZE == 16_093_355


def test_ensure_yamnet_model_sha256_verification_and_atomic_download(tmp_path: Path, monkeypatch):
    good = b"good-yamnet-bytes"
    good_sha = hashlib.sha256(good).hexdigest()
    model_dir = tmp_path / "yamnet"

    # Corrupt cache + auto_download=False -> deleted & FileNotFoundError
    _write_yamnet_model(model_dir, b"corrupt")
    with pytest.raises(FileNotFoundError, match="audio_alarms_auto_download"):
        ensure_yamnet_model(model_dir, auto_download=False, sha256=good_sha)
    assert not (model_dir / "yamnet.onnx").exists()

    # Tampered download -> RuntimeError, .part cleaned up
    monkeypatch.setattr(audio_mod, "_download", lambda _u, dest: dest.write_bytes(b"bad"))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_yamnet_model(model_dir, auto_download=True, sha256=good_sha)
    assert list(model_dir.iterdir()) == []

    # Good download lands atomically
    def good_dl(url: str, dest: Path) -> None:
        assert url == audio_mod.YAMNET_URL and dest.name.endswith(".part")
        dest.write_bytes(good)

    monkeypatch.setattr(audio_mod, "_download", good_dl)
    path = ensure_yamnet_model(model_dir, auto_download=True, sha256=good_sha)
    assert path.read_bytes() == good
    # Verified cache hit skips re-download
    monkeypatch.setattr(audio_mod, "_download", lambda _u, _d: (_ for _ in ()).throw(AssertionError()))
    assert ensure_yamnet_model(model_dir, auto_download=True, sha256=good_sha) == path


def test_yamnet_stream_state_sliding_window_and_hop():
    st = YamnetStreamState(window_samples=YAMNET_WINDOW_SAMPLES, hop_samples=YAMNET_HOP_SAMPLES)
    # 3 chunks of 4096 = 12288 < 15600 -> no window yet
    for _ in range(3):
        assert st.push(np.ones(4096, dtype=np.float32)) == []
    # 4th chunk -> 16384 >= 15600 -> 1 window, 784 trailing samples (~49ms), 8704 left in buffer
    wins = st.push(np.ones(4096, dtype=np.float32))
    assert len(wins) == 1
    assert wins[0][0].shape == (YAMNET_WINDOW_SAMPLES,)
    assert wins[0][1] == round((16384 - YAMNET_WINDOW_SAMPLES) * 1000 / 16000)
    assert len(st.buf) == 16384 - YAMNET_HOP_SAMPLES

    # Large burst of 2 seconds (32000 samples) yields multiple evenly spaced hops
    st.reset()
    burst = st.push(np.arange(32_000, dtype=np.float32))
    assert len(burst) == 3
    assert burst[0][1] - burst[1][1] == 480
    assert burst[1][1] - burst[2][1] == 480
    assert float(burst[1][0][0]) == float(YAMNET_HOP_SAMPLES)


@pytest.mark.parametrize("rank", [1, 2])
async def test_yamnet_classifier_handles_1d_and_2d_inputs(tmp_path: Path, rank: int):
    model_dir = tmp_path / f"yamnet_{rank}d"
    sha = _write_yamnet_model(model_dir)
    session = _FakeYamnetSession(input_rank=rank, active_idx=AUDIOSET_BARK)
    clf = YamnetAudioClassifier(
        model_dir=model_dir, auto_download=False, sha256=sha, session_factory=lambda _p: session
    )
    assert not clf.ready
    await clf.prepare()
    await clf.prepare()  # idempotent
    assert clf.ready and clf.last_error is None

    stream = YamnetStreamState()
    # Values slightly above 1.0 are clipped cleanly to [-1, 1]
    wav = np.full(YAMNET_WINDOW_SAMPLES, 1.2, dtype=np.float32)
    results = await clf.process(stream, wav)
    assert len(results) == 1
    alarm_scores, win_rms, trailing_ms = results[0]
    assert trailing_ms == 0 and win_rms > 0.5
    assert alarm_scores["alrmBark"] == pytest.approx(0.88)
    assert session.calls[0][0] == ["output_0"]
    assert clf.windows_inferred == 1
    st = clf.status()
    assert st["ready"] is True and st["windowsInferred"] == 1 and "yamnet-onnx@" in st["model"]


async def test_yamnet_classifier_rejects_bad_sha_and_bad_output_shape(tmp_path: Path):
    model_dir = tmp_path / "yamnet_bad"
    _write_yamnet_model(model_dir, b"wrong")
    clf_bad_sha = YamnetAudioClassifier(
        model_dir=model_dir, auto_download=False, sha256="0" * 64, session_factory=lambda _p: _FakeYamnetSession()
    )
    with pytest.raises(FileNotFoundError):
        await clf_bad_sha.prepare()
    assert not clf_bad_sha.ready and clf_bad_sha.last_error

    sha2 = _write_yamnet_model(model_dir, b"valid-bytes")

    class _BadOutSession(_FakeYamnetSession):
        def get_outputs(self) -> list[_TensorSpec]:
            return [_TensorSpec("output_0", ["frames", 10])]

    clf_bad_out = YamnetAudioClassifier(
        model_dir=model_dir, auto_download=False, sha256=sha2, session_factory=lambda _p: _BadOutSession()
    )
    with pytest.raises(RuntimeError, match="Unexpected YAMNet output shape"):
        await clf_bad_out.prepare()
    assert not clf_bad_out.ready and clf_bad_out.last_error


def _real_yamnet_dir() -> Path | None:
    raw = os.environ.get("KEYSTONE_TEST_YAMNET_DIR", "")
    if not raw:
        return None
    path = Path(raw) / "yamnet.onnx"
    if not path.is_file() or audio_mod._sha256_file(path) != YAMNET_SHA256:
        return None
    return Path(raw)


@pytest.mark.skipif(_real_yamnet_dir() is None, reason="set KEYSTONE_TEST_YAMNET_DIR to a verified model")
async def test_real_yamnet_model_contract():
    clf = YamnetAudioClassifier(model_dir=_real_yamnet_dir(), auto_download=False)  # type: ignore[arg-type]
    await clf.prepare()
    scores = clf.infer_window_sync(np.zeros(YAMNET_WINDOW_SAMPLES, dtype=np.float32))
    assert scores.shape == (YAMNET_NUM_CLASSES,)
    assert scores.dtype == np.float32 and np.all((scores >= 0.0) & (scores <= 1.0))


# --------------------------------------------------------------------------------------------
# AiPortService integration: lazy loading, shared PCM stream, status & dynamic toggling
# --------------------------------------------------------------------------------------------


async def test_lazy_loading_silero_only_vs_yamnet_only_vs_both_shared_ffmpeg(
    tmp_path: Path, monkeypatch
):
    # 1. Construction loads neither model
    cfg = Config(state_dir=tmp_path / "state_lazy").resolve_defaults()
    svc_raw = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    assert isinstance(svc_raw.audio_classifier, YamnetAudioClassifier)
    assert not svc_raw.audio_vad.ready and not svc_raw.audio_classifier.ready
    assert not svc_raw.audio_vad.model_dir.exists() and not svc_raw.audio_classifier.model_dir.exists()

    # 2a. Only alrmSpeak enabled with YAMNet verify disabled -> loads Silero VAD, does NOT load YAMNet
    vad1, clf1 = _FakeVad(), _FakeClassifier()
    svc1 = _service(
        tmp_path / "speak_only", vad_yamnet_verify=False, fake_vad=vad1, fake_classifier=clf1
    )
    sent1 = _capture(svc1)
    cam1 = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-eof", audio=True)
    svc1._cameras[CAM] = cam1
    await svc1._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=1))
    await _wait_for(lambda: len(_audio(sent1)) >= 2)
    assert vad1.prepared >= 1 and clf1.prepared == 0 and clf1.verify_calls == 0
    st1 = svc1.status()
    assert st1["audioAlarmsEnabled"] is True
    assert st1["audioClassifier"]["ready"] is False
    assert st1["pairedCameras"][0]["enabledAudioTypes"] == ["alrmSpeak"]
    assert st1["audioEventsByType"] == {"alrmSpeak": 1}
    assert st1["pairedCameras"][0]["audioEventsByType"] == {"alrmSpeak": 1}
    await svc1._stop_camera_pipelines(cam1)

    # 2b. Only alrmSpeak enabled with default YAMNet verify -> lazily loads YAMNet on speech candidate
    vad1b, clf1b = _FakeVad(), _FakeClassifier()
    svc1b = _service(tmp_path / "speak_verify", fake_vad=vad1b, fake_classifier=clf1b)
    sent1b = _capture(svc1b)
    cam1b = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-eof", audio=True)
    svc1b._cameras[CAM] = cam1b
    await svc1b._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=1))
    await _wait_for(lambda: len(_audio(sent1b)) >= 2)
    assert vad1b.prepared >= 1 and clf1b.prepared == 1 and clf1b.verify_calls == 1
    assert clf1b.calls == 0  # Streaming 8-alarm classifier loop did not run
    await svc1b._stop_camera_pipelines(cam1b)

    # 3. Only alrmBark enabled -> loads YAMNet, does NOT load Silero VAD
    vad2, clf2 = _FakeVad(), _FakeClassifier()
    svc2 = _service(tmp_path / "bark_only", fake_vad=vad2, fake_classifier=clf2)
    sent2 = _capture(svc2)
    cam2 = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-hold", audio=True)
    svc2._cameras[CAM] = cam2
    await svc2._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=0, enableAlrmBark=1))
    await _wait_for(lambda: any(e["alrmBark"] == "enter" for e in _audio(sent2)))
    assert clf2.prepared >= 1 and vad2.prepared == 0
    enter_ev = next(e for e in _audio(sent2) if e["alrmBark"] == "enter")
    _assert_full_9_key_payload(enter_ev, {"alrmBark": "enter"}, should_close=False)
    st2 = svc2.status()
    assert st2["audioClassifier"]["ready"] is True
    assert st2["audioVad"]["ready"] is False
    assert st2["pairedCameras"][0]["enabledAudioTypes"] == ["alrmBark"]
    assert st2["audioEventsByType"] == {"alrmBark": 1}
    await svc2._stop_camera_pipelines(cam2)
    assert _audio(sent2)[-1]["alrmBark"] == "leave"

    # 4. Both alrmSpeak and alrmBark enabled -> ONE shared ffmpeg process feeds both models
    spawned: list[int] = []
    real_exec = asyncio.create_subprocess_exec

    async def counting_exec(*args: Any, **kw: Any):
        proc = await real_exec(*args, **kw)
        spawned.append(proc.pid)
        return proc

    monkeypatch.setattr(aiport_mod.asyncio, "create_subprocess_exec", counting_exec)
    vad3, clf3 = _FakeVad(), _FakeClassifier()
    svc3 = _service(tmp_path / "both", fake_vad=vad3, fake_classifier=clf3)
    sent3 = _capture(svc3)
    cam3 = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-hold", audio=True)
    svc3._cameras[CAM] = cam3
    await svc3._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=1, enableAlrmBark=1))
    await _wait_for(
        lambda: any(e["alrmSpeak"] == "enter" for e in _audio(sent3))
        and any(e["alrmBark"] == "enter" for e in _audio(sent3))
    )
    assert len(spawned) == 1  # single shared 16 kHz PCM ffmpeg process!
    assert vad3.prepared >= 1 and clf3.prepared >= 1
    assert svc3.status()["pairedCameras"][0]["enabledAudioTypes"] == ["alrmBark", "alrmSpeak"]
    assert svc3.status()["audioEventsByType"] == {"alrmSpeak": 1, "alrmBark": 1}

    # Dynamically disable alrmSpeak while alrmBark stays active -> flushes alrmSpeak leave,
    # keeps alrmBark="moving" and does NOT restart ffmpeg!
    await svc3._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=0, enableAlrmBark=1))
    assert len(spawned) == 1
    assert cam3.audio_vad_task is not None and not cam3.audio_vad_task.done()
    assert not cam3.audio_speak_enabled
    partial_leaves = [e for e in _audio(sent3) if e["alrmSpeak"] == "leave"]
    assert partial_leaves and partial_leaves[-1]["alrmBark"] == "moving"

    # Stopping camera flushes remaining alrmBark leave (closing event)
    await svc3._stop_camera_pipelines(cam3)
    _assert_full_9_key_payload(_audio(sent3)[-1], {"alrmBark": "leave"}, should_close=True)


# --------------------------------------------------------------------------------------------
# FLV relay audio startup fallback and reconnect retry
# --------------------------------------------------------------------------------------------


@pytest.fixture
def wait_for_fake_ffmpeg_startup(monkeypatch):
    """Start the short header deadline once the fake has produced or withheld its header."""
    spawn = asyncio.create_subprocess_exec

    async def spawn_ready(*args, **kwargs):
        proc = await spawn(*args, **kwargs)
        try:
            assert proc.stderr is not None
            async with asyncio.timeout(10):
                assert await proc.stderr.readline() == b"ready\n"
        except BaseException:
            await terminate_process(proc)
            raise
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_ready)


@pytest.mark.parametrize(
    ("startup_error", "fallback_reason"),
    [
        pytest.param(None, "FLV header timed out", id="timeout"),
        pytest.param(
            "Error initializing output stream 0:1 --",
            "FFmpeg could not initialize audio",
            id="legacy-audio-eof",
        ),
        pytest.param(
            "[aost#0:1/aac @ 0x123] [enc:aac @ 0x456] Error while opening encoder\n"
            "[out#0/flv @ 0x789] Nothing was written into output file",
            "FFmpeg could not initialize audio",
            id="audio-eof-followed-by-muxer-error",
        ),
        pytest.param(
            "[tcp @ 0x123] Connection refused\nError opening input files: Connection refused",
            None,
            id="input-eof",
        ),
    ],
)
@pytest.mark.usefixtures("wait_for_fake_ffmpeg_startup")
async def test_flv_relay_recovers_from_header_failure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    startup_error: str | None,
    fallback_reason: str | None,
):
    """Audio startup failures fall back to video-only and input errors keep audio on."""
    assert DEFAULT_AUDIO_HEADER_TIMEOUT == 15.0

    avc_seq = bytes.fromhex("170000000001640028ffe100046764002801000468ee06e0")
    aac_seq = bytes.fromhex("af001190")
    keyframe = b"\x17\x01\x00\x00\x00\x00\x00\x00\x04\x65\x88\x84\x21"
    pframe = b"\x27\x01\x00\x00\x00\x00\x00\x00\x04\x41\x9a\x22\x10"
    audio_pkt = b"\xaf\x01\xde\xad\xbe\xef"
    meta_body = _amf0_string("onMetaData") + encode_amf0_object(
        {"width": 1920.0, "streamname": "__KEYSTONE_STREAM__"}
    )

    state_file = tmp_path / "attempt.txt"
    log_file = tmp_path / "invocations.txt"
    fake_ffmpeg = tmp_path / "fake_flv_ffmpeg.py"
    fake_ffmpeg.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import pathlib, sys, time",
                f"state_path = pathlib.Path({str(state_file)!r})",
                f"log_path = pathlib.Path({str(log_file)!r})",
                "attempt = int(state_path.read_text()) if state_path.exists() else 0",
                "attempt += 1",
                "state_path.write_text(str(attempt))",
                "has_audio = '-an' not in sys.argv",
                "with log_path.open('a') as f:",
                "    f.write(f'{attempt}:{int(has_audio)}\\n')",
                f"meta = {build_flv_tag(0x12, meta_body, 0, extended=False)!r}",
                f"avc = {build_flv_tag(0x09, avc_seq, 0, extended=False)!r}",
                f"aac = {build_flv_tag(0x08, aac_seq, 0, extended=False)!r}",
                f"kf = {keyframe!r}",
                f"pf = {pframe!r}",
                f"au = {audio_pkt!r}",
                "def tag(t, payload, ts):",
                "    sz = len(payload)",
                "    hdr = bytes([t, (sz>>16)&255, (sz>>8)&255, sz&255, (ts>>16)&255, (ts>>8)&255, ts&255, (ts>>24)&255, 0, 0, 0])",
                "    return hdr + payload + (11 + sz).to_bytes(4, 'big')",
                "out = sys.stdout.buffer",
                f"startup_error = {startup_error!r}",
                "if attempt == 1 and has_audio:",
                "    print('ready', file=sys.stderr, flush=True)",
                "    if startup_error is None:",
                "        time.sleep(30)",
                "    else:",
                "        print(startup_error, file=sys.stderr)",
                "    sys.exit(1)",
                "flags = 0x05 if has_audio else 0x01",
                "out.write(bytes([0x46, 0x4c, 0x56, 0x01, flags, 0, 0, 0, 9, 0, 0, 0, 0]))",
                "out.write(meta + avc + (aac if has_audio else b''))",
                "out.flush()",
                "print('ready', file=sys.stderr, flush=True)",
                "ts = 0",
                "while has_audio or ts < 160:",
                "    out.write(tag(0x09, kf if ts % 80 == 0 else pf, ts))",
                "    if has_audio:",
                "        out.write(tag(0x08, au, ts + 10))",
                "    out.flush()",
                "    ts += 40",
                "    time.sleep(0.02)",
            ]
        ),
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(fake_ffmpeg.stat().st_mode | stat.S_IXUSR)

    received: list[bytearray] = []

    async def handle_ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        buf = bytearray()
        received.append(buf)
        try:
            while True:
                chunk = await reader.read(8192)
                if not chunk:
                    break
                buf.extend(chunk)
        finally:
            writer.close()

    server = await asyncio.start_server(handle_ingest, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    dest = f"tcp://127.0.0.1:{port}"

    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id=CAM,
        rtsp_url="rtsp://127.0.0.1/coldboot",
        destination=dest,
        stream_name="COLDBOOT_0",
        channel="video1",
        include_audio=True,
        audio_header_timeout=0.25 if startup_error is None else 5.0,
        audio_retry_cooldown=0.1,
    )
    try:
        with caplog.at_level(logging.INFO, logger="keystone.aiport_flv"):
            relay.start()
            await _wait_for(lambda: any(aac_seq in buf for buf in received), timeout=10.0)
        lines = log_file.read_text().strip().splitlines()
        if fallback_reason is None:
            assert lines[:2] == ["1:1", "2:1"]
            assert any("Connection refused" in record.getMessage() for record in caplog.records)
        else:
            assert lines[:3] == ["1:1", "2:0", "3:1"]
            assert any(fallback_reason in record.getMessage() for record in caplog.records)
            assert any(avc_seq in buf and aac_seq not in buf for buf in received)
        assert relay.audio_active is True
        assert relay._audio_header_failures == 0
        assert any(avc_seq in buf and aac_seq in buf for buf in received)
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


@pytest.mark.usefixtures("wait_for_fake_ffmpeg_startup")
async def test_flv_relay_skips_audio_retry_within_cooldown(tmp_path: Path):
    """While within audio_retry_cooldown, quick reconnects stay video-only instead of re-stalling."""
    avc_seq = bytes.fromhex("170000000001640028ffe100046764002801000468ee06e0")
    keyframe = b"\x17\x01\x00\x00\x00\x00\x00\x00\x04\x65\x88\x84\x21"
    meta_body = _amf0_string("onMetaData") + encode_amf0_object(
        {"width": 1920.0, "streamname": "__KEYSTONE_STREAM__"}
    )
    state_file = tmp_path / "attempt.txt"
    log_file = tmp_path / "invocations.txt"
    fake_ffmpeg = tmp_path / "fake_muted_ffmpeg.py"
    fake_ffmpeg.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import pathlib, sys, time",
                f"state_path = pathlib.Path({str(state_file)!r})",
                f"log_path = pathlib.Path({str(log_file)!r})",
                "attempt = int(state_path.read_text()) if state_path.exists() else 0",
                "attempt += 1",
                "state_path.write_text(str(attempt))",
                "has_audio = '-an' not in sys.argv",
                "with log_path.open('a') as f:",
                "    f.write(f'{attempt}:{int(has_audio)}\\n')",
                f"meta = {build_flv_tag(0x12, meta_body, 0, extended=False)!r}",
                f"avc = {build_flv_tag(0x09, avc_seq, 0, extended=False)!r}",
                f"kf = {keyframe!r}",
                "def tag(t, payload, ts):",
                "    sz = len(payload)",
                "    hdr = bytes([t, (sz>>16)&255, (sz>>8)&255, sz&255, (ts>>16)&255, (ts>>8)&255, ts&255, (ts>>24)&255, 0, 0, 0])",
                "    return hdr + payload + (11 + sz).to_bytes(4, 'big')",
                "out = sys.stdout.buffer",
                "if has_audio:",
                "    print('ready', file=sys.stderr, flush=True)",
                "    time.sleep(30)",
                "    sys.exit(0)",
                "out.write(b'FLV\\x01\\x01\\x00\\x00\\x00\\x09\\x00\\x00\\x00\\x00')",
                "out.write(meta + avc + tag(0x09, kf, 0))",
                "out.flush()",
                "print('ready', file=sys.stderr, flush=True)",
                "if attempt >= 3:",
                "    time.sleep(10)",
            ]
        ),
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(fake_ffmpeg.stat().st_mode | stat.S_IXUSR)

    async def handle_ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while await reader.read(8192):
                pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle_ingest, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id=CAM,
        rtsp_url="rtsp://127.0.0.1/muted",
        destination=f"tcp://127.0.0.1:{port}",
        stream_name="MUTED_0",
        channel="video1",
        include_audio=True,
        audio_header_timeout=0.2,
        audio_retry_cooldown=60.0,
    )
    try:
        relay.start()
        await _wait_for(
            lambda: log_file.exists() and len(log_file.read_text().strip().splitlines()) >= 3,
            timeout=10.0,
        )
        lines = log_file.read_text().strip().splitlines()
        assert lines[:3] == ["1:1", "2:0", "3:0"]
        assert relay.audio_active is False
        assert relay._audio_header_failures == 1
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


# --------------------------------------------------------------------------------------------
# Config: audio_alarms_* & flv_audio_header_timeout
# --------------------------------------------------------------------------------------------


def test_config_audio_alarms_and_flv_timeout_defaults_and_env(tmp_path: Path, monkeypatch):
    cfg = Config(state_dir=tmp_path / "state").resolve_defaults()
    ap = cfg.aiport
    assert ap.audio_alarms_enabled is True and ap.audio_alarms_auto_download is True
    assert ap.audio_alarms_threads == 1 and ap.audio_alarms_threshold == 0.35
    assert (ap.audio_alarms_hop_ms, ap.audio_alarms_hangover_ms, ap.audio_alarms_cooldown_ms) == (
        480,
        3500,
        5000,
    )
    assert ap.audio_alarms_max_event_seconds == 90.0
    assert ap.audio_alarms_min_dbfs == -42.0
    assert ap.audio_alarms_model_dir == str(cfg.state_dir / "models" / "yamnet")
    assert ap.flv_audio_header_timeout == 15.0

    monkeypatch.setenv(env_var("STATE_DIR"), str(tmp_path / "s3"))
    env = {
        "AIPORT_AUDIO_ALARMS_ENABLED": "false",
        "AIPORT_AUDIO_ALARMS_MODEL_DIR": str(tmp_path / "yamnet_models"),
        "AIPORT_AUDIO_ALARMS_AUTO_DOWNLOAD": "0",
        "AIPORT_AUDIO_ALARMS_THREADS": "2",
        "AIPORT_AUDIO_ALARMS_THRESHOLD": "0.45",
        "AIPORT_AUDIO_ALARMS_HOP_MS": "320",
        "AIPORT_AUDIO_ALARMS_HANGOVER_MS": "4000",
        "AIPORT_AUDIO_ALARMS_COOLDOWN_MS": "8000",
        "AIPORT_AUDIO_ALARMS_MAX_EVENT_SECONDS": "120",
        "AIPORT_AUDIO_ALARMS_MIN_DBFS": "-38.0",
        "AIPORT_FLV_AUDIO_HEADER_TIMEOUT": "20.5",
    }
    for key, val in env.items():
        monkeypatch.setenv(env_var(key), val)
    cfg = load_config(None)
    ap = cfg.aiport
    assert ap.audio_alarms_enabled is False and ap.audio_alarms_auto_download is False
    assert ap.audio_alarms_model_dir == str(tmp_path / "yamnet_models")
    assert (ap.audio_alarms_threads, ap.audio_alarms_threshold) == (2, 0.45)
    assert (ap.audio_alarms_hop_ms, ap.audio_alarms_hangover_ms, ap.audio_alarms_cooldown_ms) == (
        320,
        4000,
        8000,
    )
    assert ap.audio_alarms_max_event_seconds == 120.0
    assert ap.audio_alarms_min_dbfs == -38.0
    assert ap.flv_audio_header_timeout == 20.5


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("audio_alarms_threads", 0),
        ("audio_alarms_threshold", 1.2),
        ("audio_alarms_hop_ms", 50),
        ("audio_alarms_hangover_ms", 50),
        ("audio_alarms_cooldown_ms", -1),
        ("audio_alarms_max_event_seconds", 1.0),
        ("audio_alarms_min_dbfs", -91.0),
        ("audio_alarms_min_dbfs", 0.5),
        ("flv_audio_header_timeout", 1.0),
        ("flv_audio_header_timeout", 200.0),
    ],
)
def test_config_rejects_out_of_range_audio_alarms_and_flv_timeout(
    tmp_path: Path, field: str, value: Any
):
    cfg = Config(state_dir=tmp_path / "state")
    setattr(cfg.aiport, field, value)
    with pytest.raises(ValueError, match=field):
        cfg.resolve_defaults()


def test_audio_event_tracker_noise_floor_blocks_quiet_triggers_and_lets_hangover_close():
    tracker = AudioEventTracker(
        CAM,
        speak_min_dbfs=-45.0,
        alarm_min_dbfs=-42.0,
        alarm_hangover_ms=1000,
    )
    t = 10_000
    # -50 dBFS speech (rms ~0.003) and -54 dBFS glass break / bark (rms ~0.002) never enter
    for _ in range(30):
        t += FRAME_MS
        assert tracker.update_speech(0.95, 0.003, wall_ms=t, stream_ms=t, mono_ms=t) == []
    for _ in range(5):
        t += 480
        assert (
            tracker.update_alarms(
                {"alrmBark": 0.95, "alrmGlassBreak": 0.95},
                0.002,
                wall_ms=t,
                stream_ms=t,
                mono_ms=t,
            )
            == []
        )
    assert not tracker.active

    # Above floor -> enters normally, then closes via hangover if RMS drops below floor
    t += 480
    ev = tracker.update_alarms({"alrmGlassBreak": 0.85}, 0.08, wall_ms=t, stream_ms=t, mono_ms=t)
    assert len(ev) == 1 and ev[0]["alrmGlassBreak"] == "enter"
    leaves: list[dict[str, Any]] = []
    for _ in range(5):
        t += 480
        leaves += tracker.update_alarms(
            {"alrmGlassBreak": 0.90}, 0.002, wall_ms=t, stream_ms=t, mono_ms=t
        )
        if leaves:
            break
    assert len(leaves) == 1 and leaves[0]["alrmGlassBreak"] == "leave"
    assert not tracker.active


async def test_silero_vad_skips_onnx_on_silent_batch_when_gated(tmp_path: Path):
    model_dir = tmp_path / "vad_gated"
    sha = _write_model(model_dir)
    session = _FakeSession()
    det = SileroVadDetector(
        model_dir=model_dir,
        auto_download=False,
        min_dbfs=-45.0,
        sha256=sha,
        session_factory=lambda _p: session,
    )
    await det.prepare()
    stream = SileroVadStreamState()

    # Fresh dormant stream skips ONNX immediately on quiet audio (-54 dBFS)
    quiet_2 = np.full(WINDOW_SAMPLES * 2, 0.002, dtype=np.float32)
    probs_init, rms_init = await det.process(stream, quiet_2)
    assert probs_init.tolist() == [0.0, 0.0]
    assert rms_init[0] == pytest.approx(0.002, rel=1e-3)
    assert len(session.calls) == 0 and det.frames_inferred == 0

    # Loud batch wakes ONNX and mutates RNN state
    loud = np.full(WINDOW_SAMPLES * 2, 0.2, dtype=np.float32)
    probs, _ = await det.process(stream, loud)
    assert probs.tolist() == [1.0, 1.0] and len(session.calls) == 2 and det.frames_inferred == 2
    assert float(stream.state.mean()) == 2.0

    # Brief quiet gap (< SILERO_SILENCE_SKIP_FRAMES) keeps carrying state through ONNX
    probs_gap, _ = await det.process(stream, quiet_2)
    assert len(probs_gap) == 2 and len(session.calls) == 4 and det.frames_inferred == 4
    assert float(stream.state.mean()) == 4.0

    # Sustained silence reaching SILERO_SILENCE_SKIP_FRAMES resets RNN state and skips further ONNX
    remaining = SILERO_SILENCE_SKIP_FRAMES - 2
    quiet_tail = np.full(WINDOW_SAMPLES * (remaining + 4), 0.002, dtype=np.float32)
    probs_tail, _ = await det.process(stream, quiet_tail)
    assert len(session.calls) == 2 + SILERO_SILENCE_SKIP_FRAMES
    assert det.frames_inferred == 2 + SILERO_SILENCE_SKIP_FRAMES
    assert probs_tail[-4:].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert float(stream.state.mean()) == 0.0

    # Subsequent all-quiet batch hits the fast path with zero ONNX calls
    probs_dormant, _ = await det.process(stream, quiet_2)
    assert probs_dormant.tolist() == [0.0, 0.0]
    assert len(session.calls) == 2 + SILERO_SILENCE_SKIP_FRAMES


async def test_silero_vad_quiet_gap_is_batch_boundary_invariant(tmp_path: Path):
    model_dir = tmp_path / "vad_invariance"
    sha = _write_model(model_dir)

    class _StatefulSession(_FakeSession):
        def run(self, _names, feeds):
            state = feeds["state"]
            x = feeds["input"]
            # Output depends nonlinearly on carried recurrent state and current frame
            next_state = state * 0.9 + float(np.mean(np.abs(x)))
            prob = float(np.clip(next_state.mean(), 0.0, 1.0))
            self.calls.append((x.copy(), state.copy()))
            return [np.array([[prob]], dtype=np.float32), next_state.astype(np.float32)]

    det_a = SileroVadDetector(
        model_dir=model_dir,
        auto_download=False,
        min_dbfs=-45.0,
        sha256=sha,
        session_factory=lambda _p: _StatefulSession(),
    )
    det_b = SileroVadDetector(
        model_dir=model_dir,
        auto_download=False,
        min_dbfs=-45.0,
        sha256=sha,
        session_factory=lambda _p: _StatefulSession(),
    )
    await det_a.prepare()
    await det_b.prepare()

    loud_4 = np.full(WINDOW_SAMPLES * 4, 0.25, dtype=np.float32)
    quiet_8 = np.full(WINDOW_SAMPLES * 8, 0.002, dtype=np.float32)
    quiet_40 = np.full(WINDOW_SAMPLES * 40, 0.002, dtype=np.float32)
    pcm = np.concatenate([loud_4, quiet_8, loud_4, quiet_40, loud_4])

    # Partition A: 8-frame batches (puts quiet_8 in one batch)
    stream_a = SileroVadStreamState()
    out_a = []
    for pos in range(0, len(pcm), WINDOW_SAMPLES * 8):
        p, _ = await det_a.process(stream_a, pcm[pos : pos + WINDOW_SAMPLES * 8])
        out_a.append(p)

    # Partition B: shifted batches (4 frames first, then 8-frame batches, splitting quiet_8 across batches)
    stream_b = SileroVadStreamState()
    out_b = []
    p0, _ = await det_b.process(stream_b, pcm[: WINDOW_SAMPLES * 4])
    out_b.append(p0)
    for pos in range(WINDOW_SAMPLES * 4, len(pcm), WINDOW_SAMPLES * 8):
        p, _ = await det_b.process(stream_b, pcm[pos : pos + WINDOW_SAMPLES * 8])
        out_b.append(p)

    probs_a = np.concatenate(out_a)
    probs_b = np.concatenate(out_b)
    assert np.allclose(probs_a, probs_b, atol=1e-7)
    assert np.allclose(stream_a.state, stream_b.state, atol=1e-7)
    assert np.allclose(stream_a.context, stream_b.context, atol=1e-7)
    assert det_a.frames_inferred == det_b.frames_inferred


async def test_yamnet_skips_onnx_on_silent_windows_and_handles_mixed_bursts(tmp_path: Path):
    model_dir = tmp_path / "yamnet_gated"
    sha = _write_yamnet_model(model_dir)
    session = _FakeYamnetSession(input_rank=1, active_idx=AUDIOSET_BARK)
    clf = YamnetAudioClassifier(
        model_dir=model_dir,
        auto_download=False,
        min_dbfs=-42.0,
        sha256=sha,
        session_factory=lambda _p: session,
    )
    await clf.prepare()
    stream = YamnetStreamState()

    # Silent window (-54 dBFS) skips ONNX and returns all-zero alarm scores with true RMS
    silent = np.full(YAMNET_WINDOW_SAMPLES, 0.002, dtype=np.float32)
    res_silent = await clf.process(stream, silent)
    assert len(res_silent) == 1
    scores_s, rms_s, _ = res_silent[0]
    assert all(v == 0.0 for v in scores_s.values())
    assert rms_s == pytest.approx(0.002, rel=1e-3)
    assert len(session.calls) == 0 and clf.windows_inferred == 0

    # Mixed burst: 1st window silent, 2nd window loud -> only the loud window invokes ONNX
    stream.reset()
    mixed = np.concatenate(
        [
            np.full(YAMNET_WINDOW_SAMPLES, 0.001, dtype=np.float32),
            np.full(YAMNET_HOP_SAMPLES, 0.25, dtype=np.float32),
        ]
    )
    res_mixed = await clf.process(stream, mixed)
    assert len(res_mixed) == 2
    assert all(v == 0.0 for v in res_mixed[0][0].values())
    assert res_mixed[1][0]["alrmBark"] == pytest.approx(0.88)
    assert stream.last_diagnostics[0] == ""
    assert "peak=0.25" in stream.last_diagnostics[1]
    assert "Bark:0.88" in stream.last_diagnostics[1]
    assert len(session.calls) == 1 and clf.windows_inferred == 1

    # Disabling gate with -90 dBFS runs ONNX even on pure zeros
    clf_ungated = YamnetAudioClassifier(
        model_dir=model_dir,
        auto_download=False,
        min_dbfs=-90.0,
        sha256=sha,
        session_factory=lambda _p: session,
    )
    await clf_ungated.prepare()
    stream.reset()
    await clf_ungated.process(stream, np.zeros(YAMNET_WINDOW_SAMPLES, dtype=np.float32))
    assert len(session.calls) == 2 and clf_ungated.windows_inferred == 1


def test_format_yamnet_diagnostics_names_known_and_unknown_classes():
    raw = _scores({AUDIOSET_SHATTER: 0.72, AUDIOSET_GLASS: 0.58, 499: 0.31})
    diag = format_yamnet_diagnostics(raw, peak=0.45)
    assert diag == "peak=0.45 top=Shatter:0.72,Glass:0.58,c499:0.31"
    assert format_yamnet_diagnostics(np.zeros(YAMNET_NUM_CLASSES, dtype=np.float32), peak=0.0) == "peak=0.00"


@pytest.mark.parametrize(
    ("hop_ms", "pulse_start_ms", "pulse_end_ms", "should_trigger"),
    [
        # Single <=450 ms pulse spans multiple overlapping 975 ms windows (3 at 480 ms hop,
        # 10-12 at 100 ms hop) and must NOT trigger any sustained alarm.
        (480, 800, 1200, False),
        (100, 800, 1000, False),
        (100, 800, 1200, False),
        # Genuine multi-second sound triggers cleanly at both default and fine hops.
        (480, 500, 2600, True),
        (100, 500, 2600, True),
    ],
)
async def test_sustained_alarms_ignore_short_overlapping_pulses(
    tmp_path: Path,
    hop_ms: int,
    pulse_start_ms: int,
    pulse_end_ms: int,
    should_trigger: bool,
):
    model_dir = tmp_path / f"yamnet_{hop_ms}_{pulse_start_ms}_{pulse_end_ms}"
    sha = _write_yamnet_model(model_dir)
    clf = YamnetAudioClassifier(
        model_dir=model_dir,
        auto_download=False,
        sha256=sha,
        session_factory=lambda _p: _FakeYamnetSession(active_idx=AUDIOSET_BARK),
    )
    await clf.prepare()

    total_ms = 4000
    pcm = np.zeros(total_ms * 16, dtype=np.float32)
    pcm[pulse_start_ms * 16 : pulse_end_ms * 16] = 0.5
    stream = YamnetStreamState(hop_samples=hop_ms * 16)
    tracker = AudioEventTracker(CAM, alarm_hop_ms=hop_ms)
    for alarm_type in ("alrmBark", "alrmBabyCry", "alrmSmoke", "alrmCmonx", "alrmSiren", "alrmBurglar"):
        assert tracker.rules[alarm_type].min_windows == tracker.rules["alrmBark"].min_windows
    enters: list[dict[str, Any]] = []
    for scores, rms, trailing in await clf.process(stream, pcm):
        t = total_ms - trailing
        for payload in tracker.update_alarms(
            scores, rms, wall_ms=t, stream_ms=t, mono_ms=t, hop_ms=hop_ms
        ):
            if payload["alrmBark"] == "enter":
                enters.append(payload)
    assert bool(enters) is should_trigger


async def test_emit_audio_event_logs_diagnostics_only_on_enter(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    import logging

    svc = _service(tmp_path / "diag_log")
    _capture(svc)
    cam = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/diag", audio=True)
    enter_payload = build_smart_audio_payload(
        device_id=CAM,
        edge="enter",
        audio_type="alrmGlassBreak",
        event_id=1,
        clock_wall=1_000_000,
        clock_stream=1000,
        clock_monotonic=1000,
        level_db=-18.0,
    )
    leave_payload = build_smart_audio_payload(
        device_id=CAM,
        edge="leave",
        audio_type="alrmGlassBreak",
        event_id=1,
        clock_wall=1_003_000,
        clock_stream=4000,
        clock_monotonic=4000,
        level_db=-55.0,
    )
    with caplog.at_level(logging.INFO, logger="keystone.aiport"):
        await svc._emit_audio_event(
            cam,
            enter_payload,
            detail="peak=0.45 top=Shatter:0.72,Glass:0.58",
            alarm_scores={"alrmGlassBreak": 0.72},
        )
        await svc._emit_audio_event(
            cam,
            leave_payload,
            detail="peak=0.01 top=c494:0.99",
            alarm_scores={"alrmGlassBreak": 0.0},
        )
    msgs = [r.getMessage() for r in caplog.records if "EventSmartAudio" in r.getMessage()]
    assert len(msgs) == 2
    assert "(alrmGlassBreak=0.72 peak=0.45 top=Shatter:0.72,Glass:0.58)" in msgs[0]
    assert "peak=" not in msgs[1]


async def test_retired_tracker_does_not_open_events_across_replacement(tmp_path: Path):
    inference_started = asyncio.Event()
    release = asyncio.Event()

    class _GatedVad:
        async def prepare(self) -> None:
            return None

        async def process(self, stream: Any, samples: Any) -> tuple[list[float], list[float]]:
            inference_started.set()
            await release.wait()
            return [0.9], [1000.0]

    svc = _service(
        tmp_path, vad_enabled=True, alarms_enabled=False, fake_vad=_GatedVad()
    )
    _capture(svc)
    cam = PairedCameraState(
        device_id=CAM, stream_url="rtsp://x/speech-eof", audio=True
    )
    cam.enabled_audio_types = {"alrmSpeak"}
    tracker = svc._new_audio_tracker(cam)
    # Put the retired tracker one qualifying frame away from opening event 2.
    tracker.event_id = 1
    state = tracker._states["alrmSpeak"]
    state.active = False
    state.candidate_ms = max(0, tracker.rules["alrmSpeak"].min_duration_ms - FRAME_MS)
    state.candidate_active_ms = state.candidate_ms
    state.candidate_gap = 0
    state.candidate_peak_rms = 1000.0
    state.cooldown_until = 0
    cam.audio_tracker = tracker
    svc._cameras[CAM] = cam

    task = asyncio.create_task(svc._audio_vad_camera_loop(cam))
    await asyncio.wait_for(inference_started.wait(), timeout=5)
    # Seed the replacement while the old inference is still blocked.
    svc._retiring_cameras[id(cam)] = cam
    replacement = PairedCameraState(
        device_id=CAM, stream_url="rtsp://x/new", audio=True
    )
    replacement_tracker = svc._new_audio_tracker(replacement)
    assert replacement_tracker.event_id == 1
    svc._cameras[CAM] = replacement
    release.set()
    await asyncio.wait_for(task, timeout=5)

    # The guard must keep the retired tracker from opening event 2.
    assert tracker.event_id == 1
    seed = replacement_tracker.event_id
    for i in range(30):
        replacement_tracker.update_speech(
            1.0, 1000.0, wall_ms=i * 100, stream_ms=i * 100, mono_ms=i * 100
        )
        if replacement_tracker.event_id > seed:
            break
    assert replacement_tracker.event_id == 2


async def test_retired_tracker_does_not_open_between_batch_results(tmp_path: Path):
    inference_started = asyncio.Event()
    release_inference = asyncio.Event()
    first_emit_started = asyncio.Event()
    release_emit = asyncio.Event()

    class _GatedVad:
        async def prepare(self) -> None:
            return None

        async def process(self, stream: Any, samples: Any) -> tuple[list[float], list[float]]:
            inference_started.set()
            await release_inference.wait()
            return [0.0, 0.9], [1000.0, 1000.0]

    svc = _service(
        tmp_path, vad_enabled=True, alarms_enabled=False, fake_vad=_GatedVad()
    )
    sent: list[tuple[str, dict[str, Any]]] = []
    emits = 0

    async def gated_send(fn: str, payload: dict[str, Any] | None = None, **_kw: Any) -> int:
        nonlocal emits
        emits += 1
        if fn == "EventSmartAudio" and emits == 1:
            first_emit_started.set()
            await release_emit.wait()
        sent.append((fn, dict(payload or {})))
        return len(sent)

    svc._send_msg = gated_send  # type: ignore[method-assign]

    cam = PairedCameraState(
        device_id=CAM, stream_url="rtsp://x/speech-eof", audio=True
    )
    cam.enabled_audio_types = {"alrmSpeak"}
    tracker = svc._new_audio_tracker(cam)
    tracker.event_id = 1
    tracker.rules["alrmSpeak"] = replace(
        tracker.rules["alrmSpeak"],
        hangover_ms=0,
        cooldown_ms=0,
        min_duration_ms=0,
    )
    state = tracker._states["alrmSpeak"]
    state.active = True
    state.last_hit_mono = -1
    state.start_mono = -1
    state.peak_rms = 1000.0
    state.cooldown_until = 0
    cam.audio_tracker = tracker
    svc._cameras[CAM] = cam

    task = asyncio.create_task(svc._audio_vad_camera_loop(cam))
    await asyncio.wait_for(inference_started.wait(), timeout=5)
    release_inference.set()
    await asyncio.wait_for(first_emit_started.wait(), timeout=5)

    # Replace while the first result's leave is suspended in the emit.
    svc._retiring_cameras[id(cam)] = cam
    replacement = PairedCameraState(
        device_id=CAM, stream_url="rtsp://x/new", audio=True
    )
    replacement_tracker = svc._new_audio_tracker(replacement)
    assert replacement_tracker.event_id == 1
    svc._cameras[CAM] = replacement
    release_emit.set()
    await asyncio.wait_for(task, timeout=5)

    # The second batch result must not open event 2 on the retired tracker.
    assert tracker.event_id == 1
    seed = replacement_tracker.event_id
    for i in range(30):
        replacement_tracker.update_speech(
            1.0, 1000.0, wall_ms=i * 100, stream_ms=i * 100, mono_ms=i * 100
        )
        if replacement_tracker.event_id > seed:
            break
    assert replacement_tracker.event_id == 2


# --------------------------------------------------------------------------------------------
# Speech verification (YAMNet), active duty-cycle guard & trailing PCM buffer
# --------------------------------------------------------------------------------------------


def test_score_yamnet_speech_separates_human_speech_from_birds_and_animals():
    # Genuine speech classes pass cleanly
    for idx in (
        AUDIOSET_SPEECH,
        AUDIOSET_CHILD_SPEECH,
        AUDIOSET_CONVERSATION,
        AUDIOSET_SHOUT,
        AUDIOSET_WHISPERING,
    ):
        assert score_yamnet_speech(_scores({idx: 0.62})) == pytest.approx(0.62)

    # Pure bird / owl / dove / animal / wind classes stay well below threshold
    bird = score_yamnet_speech(
        _scores({AUDIOSET_BIRD: 0.98, AUDIOSET_PIGEON: 0.94, AUDIOSET_COO: 0.59, AUDIOSET_SPEECH: 0.02})
    )
    assert bird == 0.0
    owl = score_yamnet_speech(
        _scores({AUDIOSET_OWL: 0.73, AUDIOSET_HOOT: 0.26, AUDIOSET_ANIMAL: 0.39, AUDIOSET_SPEECH: 0.06})
    )
    assert owl == 0.0

    # Moderate ambiguous speech dominated by bird/animal/wind/breathing is suppressed
    ambiguous_bird = score_yamnet_speech(
        _scores({AUDIOSET_SPEECH: 0.32, AUDIOSET_WILD_ANIMALS: 0.58, AUDIOSET_BIRD: 0.55})
    )
    assert ambiguous_bird == 0.0
    ambiguous_wind = score_yamnet_speech(
        _scores({AUDIOSET_SPEECH: 0.30, AUDIOSET_WIND: 0.55})
    )
    assert ambiguous_wind == 0.0
    ambiguous_breath = score_yamnet_speech(
        _scores({AUDIOSET_SPEECH: 0.28, AUDIOSET_BREATHING: 0.52})
    )
    assert ambiguous_breath == 0.0

    # Strong human speech over simultaneous background bird chirps is NOT suppressed
    speech_with_birds = score_yamnet_speech(
        _scores({AUDIOSET_SPEECH: 0.65, AUDIOSET_BIRD: 0.80, AUDIOSET_ANIMAL: 0.75})
    )
    assert speech_with_birds == pytest.approx(0.65)

    # Quiet distant human speech without dominant confounders passes
    quiet_speech = score_yamnet_speech(_scores({AUDIOSET_SPEECH: 0.28, AUDIOSET_ANIMAL: 0.02}))
    assert quiet_speech == pytest.approx(0.28)

    with pytest.raises(ValueError, match="Expected 521"):
        score_yamnet_speech(np.zeros(10, dtype=np.float32))


def test_tracker_rejects_sparse_intermittent_blips_via_duty_cycle():
    # Sparse 32 ms blips spaced 224 ms apart (within candidate_gap_ms=250) must never cheat
    # min_speech_ms=600 via gap credit, even if they repeat indefinitely — and must not build
    # up an unbounded deficit that delays genuine speech immediately afterward.
    f = _Feeder(_tracker())
    events: list[dict[str, Any]] = []
    for _ in range(120):
        events += f.feed(0.85, FRAME_MS)
        events += f.feed(0.10, 7 * FRAME_MS)  # 224 ms gap <= 250 ms
    assert events == [] and not f.tracker.active

    # Uninterrupted speech right after 120 intermittent blips must enter within min_speech_ms (608 ms)
    enter = f.feed(0.90, 19 * FRAME_MS)
    assert [e["alrmSpeak"] for e in enter] == ["enter"]

    # Natural speech with brief 64 ms stop-consonant dips (>= 50% voiced frames) still enters cleanly
    f2 = _Feeder(_tracker())
    ev2: list[dict[str, Any]] = []
    for _ in range(5):
        ev2 += f2.feed(0.90, 4 * FRAME_MS)  # 128 ms voiced
        ev2 += f2.feed(0.35, 2 * FRAME_MS)  # 64 ms stop-consonant dip
    assert [e["alrmSpeak"] for e in ev2] == ["enter"]

    # Alternating 64 ms voiced / 64 ms quiet (>= 50% duty cycle at default 600 ms minimum)
    # must not get stuck below min_duration_ms by trimming leading gaps.
    f3 = _Feeder(_tracker())
    ev3: list[dict[str, Any]] = []
    for _ in range(10):
        ev3 += f3.feed(0.90, 2 * FRAME_MS)  # 64 ms voiced
        ev3 += f3.feed(0.10, 2 * FRAME_MS)  # 64 ms quiet
    assert [e["alrmSpeak"] for e in ev3] == ["enter"]


def test_tracker_deferred_speech_enter_confirm_and_reject():
    tracker = AudioEventTracker(CAM, speak_min_speech_ms=128, heartbeat_interval_ms=60_000)
    t = 10_000

    # Feed 4 frames (128 ms) with defer_enter=True -> candidate ready, NOT active yet, event_id untouched
    for _ in range(4):
        t += FRAME_MS
        assert (
            tracker.update_speech(0.9, 0.2, wall_ms=t, stream_ms=t, mono_ms=t, defer_enter=True)
            == []
        )
    assert tracker.speech_candidate_ready is True
    assert not tracker.active and tracker.event_id == 0

    # Rejecting clears candidate state cleanly without opening an event
    tracker.reject_speech_enter()
    assert tracker.speech_candidate_ready is False
    assert not tracker.active and tracker.event_id == 0

    # Next 4 frames become ready again; confirm_speech_enter commits with backdated timestamp
    for _ in range(4):
        t += FRAME_MS
        assert (
            tracker.update_speech(0.9, 0.2, wall_ms=t, stream_ms=t, mono_ms=t, defer_enter=True)
            == []
        )
    assert tracker.speech_candidate_ready is True
    payload = tracker.confirm_speech_enter(wall_ms=t, stream_ms=t, mono_ms=t)
    assert payload is not None
    _assert_full_9_key_payload(payload, {"alrmSpeak": "enter"}, should_close=False)
    assert payload["eventId"] == 1
    assert payload["clockMonotonic"] == t - 128
    assert tracker.active and tracker.speech_candidate_ready is False

    # Confirming again while active or after flush_leave safely returns None
    assert tracker.confirm_speech_enter(wall_ms=t, stream_ms=t, mono_ms=t) is None
    tracker.flush_leave(t + 100, t + 100, t + 100)
    assert tracker.confirm_speech_enter(wall_ms=t + 100, stream_ms=t + 100, mono_ms=t + 100) is None


def test_trailing_audio_buffer_exact_alignment_and_padding():
    ring = TrailingAudioBuffer(window_samples=8, max_samples=10)
    ring.append(np.arange(1, 6, dtype=np.float32))
    # Shorter than window -> left-padded with zeros
    assert ring.window_ending_before(0).tolist() == [0, 0, 0, 1, 2, 3, 4, 5]
    ring.append(np.arange(6, 15, dtype=np.float32))
    # Exact slice ending 3 samples before end of buffer (samples 4..11)
    assert ring.window_ending_before(3).tolist() == [4, 5, 6, 7, 8, 9, 10, 11]
    assert ring.window_ending_before(0).tolist() == [7, 8, 9, 10, 11, 12, 13, 14]
    ring.trim()
    assert len(ring.buf) == 10 and ring.buf.tolist() == list(range(5, 15))
    ring.reset()
    assert len(ring.buf) == 0


async def test_yamnet_verify_speech_accepts_quiet_speech_and_rejects_bird(tmp_path: Path):
    model_dir = tmp_path / "yamnet_verify"
    sha = _write_yamnet_model(model_dir)

    # Quiet -44 dB speech (below audio_alarms_min_dbfs=-42.0) MUST still be verified by YAMNet
    quiet_speech_wav = np.full(YAMNET_WINDOW_SAMPLES, dbfs_to_rms(-44.0), dtype=np.float32)
    clf_speech = YamnetAudioClassifier(
        model_dir=model_dir,
        auto_download=False,
        min_dbfs=-42.0,
        sha256=sha,
        session_factory=lambda _p: _FakeYamnetSession(
            active_idx=AUDIOSET_SPEECH, fixed_score=0.72
        ),
    )
    await clf_speech.prepare()
    ok, score, diag = await clf_speech.verify_speech(quiet_speech_wav, threshold=0.20)
    assert ok is True and score == pytest.approx(0.72) and "Speech:0.72" in diag
    assert clf_speech.status()["speechVerified"] == 1 and clf_speech.status()["speechRejected"] == 0

    # Owl/bird audio is rejected and formatted with readable AudioSet labels
    clf_bird = YamnetAudioClassifier(
        model_dir=model_dir,
        auto_download=False,
        sha256=sha,
        session_factory=lambda _p: _FakeYamnetSession(active_idx=AUDIOSET_OWL, fixed_score=0.73),
    )
    await clf_bird.prepare()
    ok_b, score_b, diag_b = await clf_bird.verify_speech(
        np.full(YAMNET_WINDOW_SAMPLES, 0.05, dtype=np.float32), threshold=0.20
    )
    assert ok_b is False and score_b == 0.0 and "Owl:0.73" in diag_b
    assert clf_bird.status()["speechVerified"] == 0 and clf_bird.status()["speechRejected"] == 1


async def test_aiport_loop_yamnet_rejects_bird_and_fails_open_when_unavailable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    # 1. Bird audio: Silero VAD triggers candidate, YAMNet rejects -> zero EventSmartAudio sent
    bird_clf = _FakeClassifier(
        verify_fn=lambda _n, _wav, _thr: (False, 0.05, "peak=0.09 top=Owl:0.73,Hoot:0.26")
    )
    svc_bird = _service(tmp_path / "bird", fake_classifier=bird_clf)
    sent_bird = _capture(svc_bird)
    cam_bird = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-eof", audio=True)
    svc_bird._cameras[CAM] = cam_bird
    with caplog.at_level(logging.DEBUG, logger="keystone.aiport"):
        await svc_bird._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=1))
        await _wait_for(lambda: bird_clf.verify_calls >= 1)
        await asyncio.sleep(0.05)
    assert _audio(sent_bird) == []
    assert any("rejected alrmSpeak candidate" in r.getMessage() for r in caplog.records)
    assert all(len(w) == YAMNET_WINDOW_SAMPLES for w in bird_clf.verify_windows)
    await svc_bird._stop_camera_pipelines(cam_bird)

    # 2. YAMNet unavailable (prepare raises) -> fails open so Silero speech still emits
    class _FailingClassifier(_FakeClassifier):
        async def prepare(self) -> None:
            self.prepared += 1
            raise FileNotFoundError("yamnet.onnx missing")

    fail_clf = _FailingClassifier()
    svc_fail = _service(tmp_path / "fail_open", fake_classifier=fail_clf)
    sent_fail = _capture(svc_fail)
    cam_fail = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-eof", audio=True)
    svc_fail._cameras[CAM] = cam_fail
    await svc_fail._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=1))
    await _wait_for(lambda: len(_audio(sent_fail)) >= 2)
    assert [e["alrmSpeak"] for e in _audio(sent_fail)[:2]] == ["enter", "leave"]
    assert fail_clf.prepared == 1  # backed off for 60s instead of hammering prepare
    await svc_fail._stop_camera_pipelines(cam_fail)


class _GatedVerifyClassifier(_FakeClassifier):
    def __init__(self, started: asyncio.Event, release: asyncio.Event) -> None:
        super().__init__()
        self._started = started
        self._release = release

    async def verify_speech(
        self, waveform: np.ndarray, *, threshold: float = 0.20
    ) -> tuple[bool, float, str]:
        self._started.set()
        await self._release.wait()
        return True, 0.95, "peak=0.50 top=Speech:0.95"


async def test_retired_tracker_does_not_open_across_suspended_yamnet_verify(tmp_path: Path):
    verify_started = asyncio.Event()
    release_verify = asyncio.Event()
    svc = _service(
        tmp_path / "retire_verify",
        fake_classifier=_GatedVerifyClassifier(verify_started, release_verify),
    )
    _capture(svc)
    cam = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-eof", audio=True)
    cam.enabled_audio_types = {"alrmSpeak"}
    tracker = svc._new_audio_tracker(cam)
    tracker.event_id = 1
    cam.audio_tracker = tracker
    svc._cameras[CAM] = cam

    task = asyncio.create_task(svc._audio_vad_camera_loop(cam))
    await asyncio.wait_for(verify_started.wait(), timeout=5)
    # Replace camera while verify_speech is suspended
    svc._retiring_cameras[id(cam)] = cam
    replacement = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/new", audio=True)
    svc._cameras[CAM] = replacement
    release_verify.set()
    await asyncio.wait_for(task, timeout=5)
    assert tracker.event_id == 1 and not tracker.active


async def test_yamnet_verify_runtime_error_fails_open_without_restarting_decoder(tmp_path: Path):
    def _boom(_n: int, _wav: np.ndarray, _thr: float):
        raise RuntimeError("onnx runtime failure")

    clf = _FakeClassifier(verify_fn=_boom)
    svc = _service(tmp_path / "verify_err", fake_classifier=clf)
    sent = _capture(svc)
    cam = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-eof", audio=True)
    svc._cameras[CAM] = cam
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=1))
    await _wait_for(lambda: len(_audio(sent)) >= 2)
    assert [e["alrmSpeak"] for e in _audio(sent)[:2]] == ["enter", "leave"]
    assert clf.verify_calls == 1
    assert cam.audio_tracker is not None and not cam.audio_tracker.speech_candidate_ready
    await svc._stop_camera_pipelines(cam)

    # _flush_audio_leave also clears a pending (not-yet-active) candidate on teardown
    tracker = svc._new_audio_tracker(cam)
    cam.audio_tracker = tracker
    t = 5000
    for _ in range(20):
        t += FRAME_MS
        tracker.update_speech(0.95, 0.2, wall_ms=t, stream_ms=t, mono_ms=t, defer_enter=True)
    assert tracker.speech_candidate_ready and not tracker.active
    await svc._flush_audio_leave(cam)
    assert not tracker.speech_candidate_ready


async def test_disabling_speech_during_suspended_yamnet_verify_emits_no_speech_event(
    tmp_path: Path,
):
    verify_started = asyncio.Event()
    release_verify = asyncio.Event()
    svc = _service(
        tmp_path / "disable_during_verify",
        fake_classifier=_GatedVerifyClassifier(verify_started, release_verify),
    )
    svc.config.aiport.audio_vad_min_speech_ms = 64  # short enough for remaining frames in one batch
    sent = _capture(svc)
    cam = PairedCameraState(device_id=CAM, stream_url="rtsp://cam/speech-eof", audio=True)
    svc._cameras[CAM] = cam
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=1, enableAlrmBark=1))
    await asyncio.wait_for(verify_started.wait(), timeout=5)
    # Disable speech while keeping alrmBark enabled so the shared audio decoder stays running
    await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=0, enableAlrmBark=1))
    release_verify.set()
    await asyncio.sleep(0.1)
    assert all(e.get("alrmSpeak") != "enter" for e in _audio(sent))
    await svc._stop_camera_pipelines(cam)


async def test_smart_audio_falls_back_to_direct_rtsp_when_relay_is_video_only(tmp_path: Path):
    """When the shared relay fell back to -an, Smart Audio recovers via direct RTSP."""
    svc = _service(tmp_path / "video_only_relay")
    sent = _capture(svc)
    relay = FlvStreamRelay(
        ffmpeg_path=svc.config.ffmpeg_path,
        device_id=CAM,
        rtsp_url="rtsp://cam/speech-hold",
        include_audio=True,
    )
    relay._use_audio = False  # Simulates prior _AudioHeaderError video-only fallback
    cam = PairedCameraState(
        device_id=CAM, stream_url="rtsp://cam/speech-hold", audio=True, relay=relay
    )
    svc._cameras[CAM] = cam
    try:
        await svc._dispatch_rpc("ChangeAudioEventsSettings", _settings(speak=1))
        await _wait_for(lambda: any(e.get("alrmSpeak") == "enter" for e in _audio(sent)))
        assert not relay._local_subscribers
    finally:
        await svc._stop_camera_pipelines(cam)
