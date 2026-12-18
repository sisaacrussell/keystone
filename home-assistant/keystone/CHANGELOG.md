# Changelog

## 0.1.15

- Runs Keystone 0.1.15. See its [release notes](https://github.com/seeARMS/keystone/releases/tag/v0.1.15).

## 0.1.14

- Runs Keystone 0.1.14. See its [release notes](https://github.com/seeARMS/keystone/releases/tag/v0.1.14).

## 0.1.13

- Runs Keystone 0.1.13. See its [release notes](https://github.com/seeARMS/keystone/releases/tag/v0.1.13).

## 0.1.12

- Runs Keystone 0.1.12. See its [release notes](https://github.com/seeARMS/keystone/releases/tag/v0.1.12).

## 0.1.11

- Runs Keystone 0.1.11. See its [release notes](https://github.com/seeARMS/keystone/releases/tag/v0.1.11).

## 0.1.10

- Runs Keystone 0.1.10. See its [release notes](https://github.com/seeARMS/keystone/releases/tag/v0.1.10).

## 0.1.9

- Runs Keystone 0.1.9. See its [release notes](https://github.com/seeARMS/keystone/releases/tag/v0.1.9).

## 0.1.8

- Runs Keystone 0.1.8. The app's version now follows Keystone's releases, so Home Assistant offers an update whenever Keystone releases. Earlier app versions kept the Keystone build they were installed with. See the [Keystone releases](https://github.com/seeARMS/keystone/releases) for the changes since then.

## 0.1.3

- Uses the host's GPU. Home Assistant blocked the app from `/dev/dri`, so Keystone ran its models on the CPU and decoded AI Port video in software. The dashboard showed that the render node needed read/write access through its owning group, but no Home Assistant setting could grant that.
- On `amd64`, the app now builds from Keystone's Intel image. On Intel GPUs such as the N100, Keystone runs supported models with OpenVINO and decodes AI Port video with VA-API. The image is about 300 MB larger to download. Other `amd64` hosts keep running on the CPU.

## 0.1.2

- Opens the Keystone status dashboard in Home Assistant with Ingress. Select **Open Web UI** or turn on **Show in sidebar**. The dashboard is no longer bound to the host's loopback, where it could not be opened, and it accepts only Home Assistant's Ingress proxy. It uses a free port that Supervisor assigns, so it no longer collides with apps that publish host port `8088`, such as InfluxDB.

## 0.1.1

- Adds switches for Speech-to-Text, License Plate Recognition, Enhance Face, Face Recognition and AI Port, all on by default.

## 0.1.0

- Initial Home Assistant OS app for `amd64` and `aarch64`.
- Supports AI Key adoption, Find Anything with bundled PostgreSQL and pgvector, and optional event descriptions from a vision endpoint.
