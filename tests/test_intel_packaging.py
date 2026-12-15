import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "docker/Dockerfile.aio"])
def test_intel_image_is_opt_in(dockerfile):
    contents = (ROOT / dockerfile).read_text()
    stages = re.findall(r"^FROM (\S+) AS (\S+)$", contents, re.MULTILINE)
    assert stages == [
        ("python:3.12-slim-trixie", "runtime"),
        ("runtime", "cuda"),
        ("runtime", "cuda12"),
        ("runtime", "intel"),
        ("runtime", "cpu"),
    ]

    intel = contents.split("FROM runtime AS intel\n", 1)[1].partition("FROM runtime AS cpu")[0]
    assert "sh /tmp/install-intel.sh" in intel
    assert "KEYSTONE_ACCEL_FFMPEG_HWACCEL" not in contents
    if dockerfile == "Dockerfile":
        assert re.search(r"^USER keystone$", intel, re.MULTILINE)


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "docker/Dockerfile.aio"])
def test_runtime_installs_mesa_va_drivers(dockerfile):
    runtime = (ROOT / dockerfile).read_text().split(" AS runtime\n", 1)[1].split("\nFROM ", 1)[0]
    packages = runtime.split("apt-get install -y --no-install-recommends", 1)[1].split("&&", 1)[0]
    assert "mesa-va-drivers" in packages.split()


def test_intel_install_script_syntax():
    subprocess.run(["sh", "-n", ROOT / "docker/install-intel.sh"], check=True)


def test_intel_install_script_drivers_only_mode():
    script = ROOT / "docker/install-intel.sh"
    bad = subprocess.run(["sh", script, "--unknown"], capture_output=True, text=True, check=False)
    assert bad.returncode == 2
    assert "--drivers-only" in bad.stderr

    contents = script.read_text(encoding="utf-8")
    before_branch, sep, docker_tail = contents.partition('if [ "$drivers_only" -eq 1 ]; then\n')
    assert sep
    drivers_only_block, exit_sep, remainder = docker_tail.partition("\n    exit 0\nfi\n")
    assert exit_sep
    assert "intel-media-va-driver ocl-icd-libopencl1 libva-drm2 libze1" in before_branch
    assert "apt-get install" in drivers_only_block
    assert "rm -rf /var/lib/apt/lists/*" not in drivers_only_block
    assert "pip " not in drivers_only_block
    assert "rm -rf /var/lib/apt/lists/*" in remainder
    assert "pip uninstall -y onnxruntime" in remainder


@pytest.mark.parametrize("variant", ["intel", "cuda"])
def test_gpu_workflow_builds_amd64_and_publishes_only_from_upstream(variant):
    workflow = yaml.load((ROOT / ".github/workflows/docker.yml").read_text(), Loader=yaml.BaseLoader)
    assert "pull_request" in workflow["on"]
    images = workflow["jobs"]["image"]["strategy"]["matrix"]
    assert {platform["arch"] for platform in images["platform"]} == {"amd64", "arm64"}
    assert {image["name"] for image in images["image"]} == {
        "keystone", "keystone-postgres", "keystone-aio",
    }

    job = workflow["jobs"][variant]
    assert job["runs-on"] == "ubuntu-latest"
    assert {image["name"]: image["dockerfile"] for image in job["strategy"]["matrix"]["image"]} == {
        "keystone": "Dockerfile",
        "keystone-aio": "docker/Dockerfile.aio",
    }
    actions = {step.get("uses"): step["with"] for step in job["steps"] if "with" in step}
    metadata = actions["docker/metadata-action@v5"]
    assert metadata["flavor"] == f"suffix=-{variant},onlatest=true"
    assert metadata["tags"].splitlines() == [
        "type=edge,branch=main",
        "type=semver,pattern={{version}}",
        "type=semver,pattern={{major}}.{{minor}}",
        "type=sha",
    ]
    build = actions["docker/build-push-action@v6"]
    assert build["target"] == variant
    assert build["platforms"] == "linux/amd64"
    assert build["tags"] == "${{ steps.meta.outputs.tags }}"
    assert build["push"] == "${{ github.repository == 'seeARMS/keystone' && github.event_name != 'pull_request' }}"


def _build_step(job):
    workflow = yaml.load((ROOT / ".github/workflows/docker.yml").read_text(), Loader=yaml.BaseLoader)
    return next(
        step["with"] for step in workflow["jobs"][job]["steps"]
        if step.get("uses") == "docker/build-push-action@v6"
    )


def test_fork_builds_without_publishing():
    def jobs(name):
        path = ROOT / ".github/workflows" / f"{name}.yml"
        return yaml.load(path.read_text(), Loader=yaml.BaseLoader)["jobs"]

    upstream = "github.repository == 'seeARMS/keystone' &&"
    publish = f"{upstream} github.event_name != 'pull_request'"
    assert jobs("release")["release"]["if"].startswith(upstream)
    assert upstream in jobs("docs")["docs"]["env"]["DEPLOY"]
    docker = jobs("docker")
    assert docker["merge"]["if"] == publish
    assert "push=${{ " + publish + " }}" in _build_step("image")["outputs"]
    for name in ("image", "intel", "cuda"):
        login = next(step for step in docker[name]["steps"] if step.get("uses") == "docker/login-action@v3")
        assert login["if"] == publish


def test_pascal_publish_uses_the_checked_aio_image_only_on_fork_main():
    path = ROOT / ".github/workflows/cuda12-pascal-test.yml"
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert workflow["on"]["push"]["branches"] == ["main"]
    assert {"workflow_dispatch", "pull_request"} <= workflow["on"].keys()
    assert workflow["permissions"] == {"contents": "read"}
    build = workflow["jobs"]["build"]
    assert "permissions" not in build
    assert build["strategy"]["matrix"]["file"] == ["Dockerfile", "docker/Dockerfile.aio"]
    publish = workflow["jobs"]["publish"]
    assert publish["if"] == (
        "github.repository == 'sisaacrussell/keystone' && github.ref == 'refs/heads/main' && "
        "(github.event_name == 'push' || github.event_name == 'workflow_dispatch')"
    )
    assert publish["permissions"] == {"contents": "read", "packages": "write"}
    assert publish["env"]["IMAGE"] == "ghcr.io/sisaacrussell/keystone-aio:cuda-pascal"
    assert publish["env"]["DOCKERFILE"] == "docker/Dockerfile.aio"
    steps = publish["steps"]
    assert steps[:len(build["steps"])] == build["steps"]
    image = next(step["with"] for step in steps if step.get("uses") == "docker/build-push-action@v6")
    assert image["file"] == "${{ env.DOCKERFILE }}"
    assert image["target"] == "cuda12"
    assert image["platforms"] == "linux/amd64"
    assert image["tags"] == "${{ env.IMAGE }}"
    assert image["load"] == "true" and "push" not in image
    assert steps[-2]["uses"] == "docker/login-action@v3"
    assert steps[-1]["run"] == 'docker push "$IMAGE"'


def test_intel_build_caches_its_own_scope():
    intel = _build_step("intel")
    assert intel["cache-from"] == "type=gha,scope=${{ env.IMAGE }}-amd64-intel"
    assert "mode=max,scope={0}-amd64-intel" in intel["cache-to"]


def test_cuda_build_reads_the_amd64_image_cache_and_exports_none():
    # The CUDA wheel layer sits after COPY src/, so exporting it on every commit to main
    # would fill the Actions cache (#197). The runtime stage comes from the image job,
    # whose default target (cpu) is built on runtime with nothing added.
    image = _build_step("image")
    assert "target" not in image
    assert "mode=max,scope={0}-{1}" in image["cache-to"]

    cuda = _build_step("cuda")
    assert cuda["cache-from"] == image["cache-from"].replace("${{ matrix.platform.arch }}", "amd64")
    assert "cache-to" not in cuda


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "docker/Dockerfile.aio"])
@pytest.mark.parametrize("target", ["cuda", "cuda12"])
def test_cuda_stage_installs_gpu_wheels_and_leaves_provider_choice_to_the_user(dockerfile, target):
    contents = (ROOT / dockerfile).read_text()
    cuda = contents.split(f"FROM runtime AS {target}\n", 1)[1].partition("\nFROM ")[0]
    requirements = f"docker/{target}-requirements.txt"
    assert f"source={requirements}," in cuda
    assert f"!{requirements}" in (ROOT / ".dockerignore").read_text().splitlines()
    assert (ROOT / requirements).is_file()
    assert "pip uninstall -y onnxruntime" in cuda
    assert "-r /tmp/cuda-requirements.txt" in cuda
    assert "ldconfig" in cuda
    assert "NVIDIA_VISIBLE_DEVICES=all" in cuda
    # Unraid passes blank template fields, which would hide an image default.
    assert "KEYSTONE_ACCEL_PROVIDER" not in contents


def test_cuda_compose_override_pulls_prebuilt_image():
    compose = yaml.safe_load((ROOT / "docker-compose.cuda.yml").read_text())
    keystone = compose["services"]["keystone"]
    assert keystone["image"] == "ghcr.io/seearms/keystone:${KEYSTONE_IMAGE_TAG:-latest}-cuda"
    assert "build" not in keystone
    assert "pull_policy" not in keystone
    assert keystone["gpus"] == "all"
    assert keystone["environment"]["KEYSTONE_ACCEL_PROVIDER"] == "${KEYSTONE_ACCEL_PROVIDER:-cuda}"
