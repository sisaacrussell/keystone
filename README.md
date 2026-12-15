# Keystone

**A free, virtual AI Key and AI Port for UniFi Protect.**

**[Website](https://keystone.armstr.ng)** · **[Docs](https://keystone.armstr.ng/docs/)** · [Dashboard demo](https://keystone.armstr.ng/demo/) · [Install](#install) · [Which camera gets what](https://keystone.armstr.ng/docs/cameras/#ai-key-or-ai-port) · [Turn on features](https://keystone.armstr.ng/docs/after-adoption/) · [Hardware](https://keystone.armstr.ng/docs/hardware/sizing/) · [FAQ](https://keystone.armstr.ng/#faq) · By [Colin Armstrong](https://armstr.ng)

[![Latest Keystone release](https://img.shields.io/github/v/release/seeARMS/keystone)](https://github.com/seeARMS/keystone/releases/latest)
[![CI status on main](https://github.com/seeARMS/keystone/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/seeARMS/keystone/actions/workflows/ci.yml?query=branch%3Amain)
[![Apache 2.0 license](https://img.shields.io/badge/License-Apache_2.0-blue)](LICENSE)
[![Support Keystone](https://img.shields.io/badge/Support-Keystone-ea4aaa?logo=githubsponsors&logoColor=white)](https://keystone.armstr.ng/support/)

UniFi Protect's best AI features — plain-English search, detailed event descriptions, face and license plate recognition, and smart detections on third-party cameras — normally require Ubiquiti's AI Key ($799) and AI Port ($199 for up to three HD cameras). **Keystone** is free software that takes their place: run it on a computer you already own, and open models do the same jobs on your own network.

Protect adopts Keystone in **UniFi Protect → UniFi Devices** as a virtual AI Key (and optionally a virtual AI Port), just like real Ubiquiti hardware. No database hacks, no patched Protect files, and no cloud subscriptions.

**Works with both UniFi and third-party cameras.** UniFi cameras with smart detections (G4 and newer) get plain-English search and event descriptions, and G4/G5 cameras also get face and license plate recognition. Third-party ONVIF cameras (Reolink, Amcrest, or Nest through Scrypted) and older UniFi cameras without smart detections pair with the optional virtual AI Port to get all of that plus Protect's smart detections.

> Built by [Colin Armstrong](https://armstr.ng) (seeARMS on GitHub). Unofficial community project; not affiliated with or endorsed by Ubiquiti Inc. No vendor firmware, proprietary binaries, or vendor model weights are included. Tested on **UniFi Protect 7.3.74, 7.4.112, and 7.4.114**.

![UniFi Protect showing Keystone adopted as a virtual AI Key and AI Port](docs/images/protect-devices.png)

## What you get

These defaults describe the sample `config.yaml`. The guided installers prompt for feature choices, and the [Home Assistant OS app](https://keystone.armstr.ng/docs/install/home-assistant/#feature-switches) has its own defaults.

- **Plain-English & photo search (Find Anything)** — *on by default*
  Type *"red Tesla today"* or *"person with a backpack last hour"* — or upload a reference photo — right in Protect's native search bar. Works locally on CPU with no extra setup.

- **Event descriptions** — *needs a vision model (Ollama or API)*
  Turn vague *"Vehicle detected"* alerts into sentences like *"White sedan driving past on the driveway"* or *"UPS driver carrying a cardboard box to the front porch."* Checks multiple moments in each clip so passing cars aren't called parked, shares recent context across cameras, and supports one-click summaries on any event.

- **Smart detections on third-party cameras (virtual AI Port)** — *off by default*
  Pair up to **10 HD** ONVIF cameras (Reolink, Amcrest, or Nest via Scrypted) to get native person, vehicle, animal, package, and audio detections, plus custom zones, line crossing, and loitering — all inside Protect.

- **Face recognition & Enhance Face** — *off by default*
  Recognize people on G4, G5, and paired third-party cameras directly in Protect's **Faces**, optionally use household names in captions (*"Alex walks up to the front door"*), and sharpen blurry face crops with **Enhance Face**. Unknown people stay unnamed.

- **License plate recognition** — *off by default*
  Read plates locally on G4, G5, and paired third-party cameras and file them under Protect's **Known Vehicles**. Optionally map plates in `config.yaml` so captions say *"Alice's sedan pulls into the driveway."*

- **Speech transcripts & smart audio** — *off by default*
  Transcribe what was said on audio-capable cameras into Protect's event timeline (speech-to-text, *not* spoken narration of descriptions). Paired third-party cameras also support all 9 Protect Smart Audio alarms (speech, barking, baby crying, smoke/CO alarms, sirens, burglar/car alarms, car horns, and glass break).

- **Native Protect filters, alarms & Home Assistant**
  Descriptions automatically map to Protect's built-in tags (`tesla`, `ups`, `dog`, `backpack`, `red`, …) so Protect filters and automations work out of the box. Optional webhooks and MQTT send descriptions to Home Assistant or ntfy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/dashboard.png">
  <img alt="Keystone's local status dashboard: overall health, service cards, paired cameras and the activity feed" src="docs/images/dashboard-light.png">
</picture>

## Install

Every method sets up Keystone and the local search database that Protect 7.3 and later uses for Find Anything. [Compare the install methods](https://keystone.armstr.ng/docs/install/) if you're not sure which fits.

| Platform | Best for | Guide |
| --- | --- | --- |
| Home Assistant OS | A Home Assistant OS box with RAM to spare | [Home Assistant OS app](https://keystone.armstr.ng/docs/install/home-assistant/) |
| Docker Compose | Linux hosts, NAS boxes and TrueNAS SCALE | [Docker Compose](https://keystone.armstr.ng/docs/install/docker/) |
| Proxmox VE | A dedicated LXC container on a Proxmox host | [Proxmox LXC](https://keystone.armstr.ng/docs/install/proxmox-linux/#proxmox-lxc) |
| Debian or Ubuntu | A native install with systemd | [Debian and Ubuntu](https://keystone.armstr.ng/docs/install/proxmox-linux/#debian-ubuntu) |
| Unraid | Unraid servers, from Community Apps | [Unraid](https://keystone.armstr.ng/docs/install/unraid/) |
| macOS | Apple Silicon Macs, with Homebrew | [macOS](https://keystone.armstr.ng/docs/install/macos/) |
| Python | Development, or hosts without Docker | [Manual Python](https://keystone.armstr.ng/docs/install/manual-python/) |

[![Open Keystone in Home Assistant](https://my.home-assistant.io/badges/supervisor_app.svg)](https://my.home-assistant.io/redirect/supervisor_app/?app=b38078ff_keystone&repository_url=https%3A%2F%2Fgithub.com%2FseeARMS%2Fkeystone)

On a Linux host with Docker Compose and Python 3, you don't need to clone the repository:

```bash
mkdir keystone && cd keystone
curl -fsSLO https://raw.githubusercontent.com/seeARMS/keystone/main/docker-compose.yml
curl -fsSLO https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/setup-compose.py
python3 setup-compose.py
docker compose up -d
```

Then adopt Keystone in **UniFi Protect → UniFi Devices** and [turn on each feature](https://keystone.armstr.ng/docs/after-adoption/) in Keystone and in Protect.

## Documentation

The full documentation is at **[keystone.armstr.ng/docs](https://keystone.armstr.ng/docs/)**. Ask it questions with **Ask AI**, or give your AI tools [llms.txt](https://keystone.armstr.ng/docs/llms.txt): every page is also available as Markdown.

- **Start:** [Overview](https://keystone.armstr.ng/docs/) · [Supported cameras](https://keystone.armstr.ng/docs/cameras/) · [Install](https://keystone.armstr.ng/docs/install/) · [After adopting in Protect](https://keystone.armstr.ng/docs/after-adoption/) · [Troubleshooting](https://keystone.armstr.ng/docs/troubleshooting/)
- **Features:** [Find Anything](https://keystone.armstr.ng/docs/features/find-anything/) ([Dutch, French, German and Russian](https://keystone.armstr.ng/docs/features/languages/)) · [Event descriptions](https://keystone.armstr.ng/docs/features/event-descriptions/) · [Third-party cameras and the AI Port](https://keystone.armstr.ng/docs/features/third-party-cameras/) · [Face recognition](https://keystone.armstr.ng/docs/features/face-recognition/) · [License plates](https://keystone.armstr.ng/docs/features/license-plates/) · [Speech and audio](https://keystone.armstr.ng/docs/features/speech-and-audio/) · [Dashboard, metrics and integrations](https://keystone.armstr.ng/docs/features/dashboard-and-integrations/)
- **Hardware:** [Sizing](https://keystone.armstr.ng/docs/hardware/sizing/) · [Intel](https://keystone.armstr.ng/docs/hardware/intel/) · [NVIDIA](https://keystone.armstr.ng/docs/hardware/nvidia/) · [AMD](https://keystone.armstr.ng/docs/hardware/amd/) · [Apple Silicon](https://keystone.armstr.ng/docs/hardware/apple-silicon/)
- **Networking:** [Ports, VLANs and firewalls](https://keystone.armstr.ng/docs/networking/ports-and-vlans/) · [Kubernetes and dedicated IPs](https://keystone.armstr.ng/docs/networking/kubernetes-and-dedicated-ips/) · [External PostgreSQL](https://keystone.armstr.ng/docs/networking/external-postgresql/)
- **Reference:** [Configuration](https://keystone.armstr.ng/docs/reference/configuration/) · [CLI](https://keystone.armstr.ng/docs/reference/cli/) · [Architecture and security](https://keystone.armstr.ng/docs/reference/architecture-and-security/) · [Development](https://keystone.armstr.ng/docs/reference/development/)

The docs live in [`docs/content/docs`](docs/content/docs) and every page has an **Edit on GitHub** link. To contribute code, read [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues as described in [SECURITY.md](SECURITY.md).

## In the press

See the [press page](https://keystone.armstr.ng/press/) for coverage, a description to quote, key facts, the logo and screenshots. Please credit Colin Armstrong; seeARMS is his GitHub username.

## Support Keystone

Keystone is free, with every feature included. If it's useful to you, you can [leave a tip on Ko-fi](https://ko-fi.com/colinarms) (card, Apple Pay, Google Pay or PayPal, no account needed) or [sponsor it on GitHub](https://github.com/sponsors/seeARMS). Reporting bugs, sending fixes and telling other Protect owners help too; the [support page](https://keystone.armstr.ng/support/) lists them all.

## License & Acknowledgments

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

- Portions of Keystone's Protect UCP4 AI Key control, adoption/management, TLS pinning, worker/CLIP reverification, and AI Port adoption code are adapted from [Olli0103/unifi-protect-local-ai](https://github.com/Olli0103/unifi-protect-local-ai) (Apache-2.0) and modified for Keystone; see [NOTICE](NOTICE).
- Find Anything defaults to MIT-licensed OpenAI CLIP ViT-L/14 ONNX weights via [Xenova/clip-vit-large-patch14](https://huggingface.co/Xenova/clip-vit-large-patch14). The optional MIT-licensed LAION-2B OpenCLIP weights use [Immich's ONNX export](https://huggingface.co/immich-app/ViT-L-14__laion2b-s32b-b82k/tree/e5110eda8c77f29d31f35237287eb7fe0b4508a0). Both are pinned to immutable commits and SHA-256 verified on download.
- AI Port Smart Audio uses the MIT-licensed [Silero VAD](https://github.com/snakers4/silero-vad) v6.3 ONNX model (`alrmSpeak`, pinned to commit `63d4a2a`) and Apache-2.0 Google **YAMNet** ONNX via [audiomagic/yamnet-onnx](https://huggingface.co/audiomagic/yamnet-onnx) (all other 8 Protect audio alarms, pinned to commit `f25b741`, AudioSet ontology CC-BY-4.0); both are SHA-256 verified on download and load.
- Optional speech-to-text uses MIT-licensed [OpenAI Whisper](https://github.com/openai/whisper) ONNX exports from [onnx-community](https://huggingface.co/onnx-community/whisper-base) (pinned to immutable commits and SHA-256 verified on download).
- The default face models use [InsightFace](https://github.com/deepinsight/insightface) SCRFD and ArcFace (WebFace600K) ONNX weights, downloaded at runtime and SHA-256 verified; the weights are licensed by InsightFace for non-commercial research purposes only. Optional OpenCV Zoo weights are listed under [model acknowledgments](NOTICE).
- Optional Face Image Enhancement uses Apache-2.0 [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN) ONNX weights via [neurobytemind/GFPGANv1.4.onnx](https://huggingface.co/neurobytemind/GFPGANv1.4.onnx) (pinned to an immutable commit and SHA-256 verified on download).
- Optional license plate recognition uses an Apache-2.0 YOLOX plate detector, either [faisalthaheem/open-lpr-models](https://huggingface.co/faisalthaheem/open-lpr-models) `plate_yolox_tiny_640.onnx` (default) or [autolane/yolox-s-alpr](https://huggingface.co/autolane/yolox-s-alpr) `yolox_plates_s.onnx`, plus MIT-licensed [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) `cct_*_v2_global` OCR. Weights are pinned and SHA-256 verified on download and load; see [NOTICE](NOTICE).
- Optional ONVIF object detection uses Apache-2.0 [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) ONNX weights (SHA-256 verified on download).
- AI Port package detection uses Apache-2.0 [D-FINE Small Objects365](https://huggingface.co/ustc-community/dfine_s_obj365) ONNX weights via [onnx-community/dfine_s_obj365-ONNX](https://huggingface.co/onnx-community/dfine_s_obj365-ONNX) (pinned to an immutable commit and SHA-256 verified on download and load; see [NOTICE](NOTICE)).

---

Built by [Colin Armstrong](https://armstr.ng)
