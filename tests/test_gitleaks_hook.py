"""The secret-scan hook runs only a scanner whose download passed its checksum.

Copy of the tests of the same script in PetroSa2/petrosa. No network, and a home folder of its own per test.
"""

import hashlib
import io
import os
import re
import shutil
import stat
import subprocess
import tarfile
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run-gitleaks-precommit.sh"


def test_runs_the_cached_binary_with_the_staged_flags(
    tmp_path: Path,
) -> None:
    binary = tmp_path / ".cache/petrosa-gitleaks/8.18.4-checked/gitleaks"
    binary.parent.mkdir(parents=True)
    binary.write_text('#!/bin/sh\necho "ran: $@"\n', encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    done = subprocess.run(
        ["/bin/bash", str(SCRIPT), "--extra"],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert done.returncode == 0
    assert done.stdout.strip() == "ran: protect --verbose --redact --staged --extra"


# Plays curl without a network. Like the real one it hides an HTTP error unless -f is given.
FAKE_CURL = r"""#!/bin/bash
out=/dev/stdout hide_error=1
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift ;;
    -*f*) hide_error=0 ;;
    https://*) echo "$1" >> "$FAKE_DIR/urls" ;;
  esac
  shift
done
echo "$out" >> "$FAKE_DIR/outs"
case "$FAKE_MODE" in
  http-error) [ "$hide_error" = 1 ] || exit 22; echo "Not Found" > "$out" ;;
  cut-off) head -c 150000 "$FAKE_DIR/archive" > "$out"; exit 18 ;;
  held)
    head -c 150000 "$FAKE_DIR/archive" > "$out"; touch "$FAKE_DIR/held"
    for _ in $(seq 200); do [ -e "$FAKE_DIR/go" ] && break; sleep 0.05; done
    exit 18 ;;
  *) cat "$FAKE_DIR/archive" > "$out" ;;
esac
"""
GITLEAKS_TOOLS = ["cat", "chmod", "gzip", "head", "mkdir", "mktemp", "mv", "rm"]
GITLEAKS_TOOLS += ["seq", "sleep", "tar", "touch", "tr"]


class GitleaksBox:
    """A home folder, a PATH with known tools only, and a fake release archive."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.cache = folder / "home/.cache/petrosa-gitleaks/8.18.4-checked"
        self.bin = folder / "bin"
        self.bin.mkdir()
        for tool in GITLEAKS_TOOLS:
            (self.bin / tool).symlink_to(shutil.which(tool) or "/missing")
        self.add_tool("curl", FAKE_CURL)
        self.sha256sum = shutil.which("sha256sum") or "/missing"
        (self.bin / "sha256sum").symlink_to(self.sha256sum)
        self.system("Linux", "x86_64")
        scanner = b'#!/bin/sh\necho "ran: $@"\nexit 0\n' + os.urandom(300_000)
        member = tarfile.TarInfo("gitleaks")
        member.size, member.mode = len(scanner), 0o755
        with tarfile.open(folder / "archive", "w:gz") as archive:
            archive.addfile(member, io.BytesIO(scanner))

    def add_tool(self, name: str, text: str) -> None:
        (self.bin / name).write_text(text, encoding="utf-8")
        (self.bin / name).chmod(0o755)

    def system(self, name: str, machine: str) -> None:
        self.add_tool(
            "uname", f'#!/bin/sh\n[ "$1" = -s ] && echo {name} || echo {machine}\n'
        )

    def trusting_copy(self) -> str:
        """The script with its pinned values replaced by the hash of the fake archive."""
        text = SCRIPT.read_text(encoding="utf-8")
        digest = hashlib.sha256((self.folder / "archive").read_bytes()).hexdigest()
        copy = self.folder / "trusting.sh"
        copy.write_text(
            re.sub(r'"[0-9a-f]{64}"', f'"{digest}"', text), encoding="utf-8"
        )
        return str(copy)

    def env(self, mode: str) -> dict[str, str]:
        return {
            "PATH": str(self.bin),
            "HOME": str(self.folder / "home"),
            "FAKE_DIR": str(self.folder),
            "FAKE_MODE": mode,
        }

    def run(
        self, script: str = str(SCRIPT), mode: str = "good"
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["/bin/bash", script],
            capture_output=True,
            text=True,
            check=False,
            env=self.env(mode),
        )

    def cached(self) -> list[str]:
        return sorted(str(p.relative_to(self.cache)) for p in self.cache.rglob("*"))


@pytest.fixture
def box(tmp_path: Path) -> GitleaksBox:
    return GitleaksBox(tmp_path)


def test_refuses_a_download_with_another_checksum(
    box: GitleaksBox,
) -> None:
    done = box.run()
    assert done.returncode != 0
    assert "checksum mismatch" in done.stderr
    assert "ran:" not in done.stdout
    assert box.cached() == []


@pytest.mark.parametrize("mode", ["http-error", "cut-off"])
def test_keeps_nothing_of_a_failed_download(box: GitleaksBox, mode: str) -> None:
    done = box.run(box.trusting_copy(), mode)
    assert done.returncode != 0
    assert box.cached() == []
    assert "ran:" not in done.stdout
    assert "download failed" in done.stderr


def test_unpacks_and_runs_a_checked_download(box: GitleaksBox) -> None:
    script = box.trusting_copy()
    for _ in range(2):
        done = box.run(script)
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "ran: protect --verbose --redact --staged"
    assert box.cached() == ["gitleaks"]
    assert len((box.folder / "urls").read_text().splitlines()) == 1


def test_does_not_run_the_scanner_of_an_older_copy(
    box: GitleaksBox,
) -> None:
    old = box.folder / "home/.cache/petrosa-gitleaks/8.18.4/gitleaks"
    old.parent.mkdir(parents=True)
    old.write_text('#!/bin/sh\necho "unchecked"\n', encoding="utf-8")
    old.chmod(0o755)
    done = box.run(box.trusting_copy())
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ran: protect --verbose --redact --staged"
    assert len((box.folder / "urls").read_text().splitlines()) == 1


def test_stops_on_an_unknown_system(box: GitleaksBox) -> None:
    box.system("Linux", "riscv64")
    done = box.run(box.trusting_copy())
    assert done.returncode != 0
    assert "unsupported system 'Linux riscv64'" in done.stderr
    assert not (box.folder / "urls").exists()


@pytest.mark.parametrize(
    ("name", "machine", "asset", "sha256"),
    [
        (
            "Linux",
            "x86_64",
            "linux_x64",
            "ba6dbb656933921c775ee5a2d1c13a91046e7952e9d919f9bac4cec61d628e7d",
        ),
        (
            "Linux",
            "amd64",
            "linux_x64",
            "ba6dbb656933921c775ee5a2d1c13a91046e7952e9d919f9bac4cec61d628e7d",
        ),
        (
            "Linux",
            "aarch64",
            "linux_arm64",
            "bf5f7f466ebfade1296c8bd32cf7d3f592c2aa78836aa9980ffbe2cadca7a861",
        ),
        (
            "Linux",
            "arm64",
            "linux_arm64",
            "bf5f7f466ebfade1296c8bd32cf7d3f592c2aa78836aa9980ffbe2cadca7a861",
        ),
        (
            "Darwin",
            "x86_64",
            "darwin_x64",
            "1a69e5666b13cd374889cbcb1939ed1573b63b551251283d5d2329a53cf58e2f",
        ),
        (
            "Darwin",
            "arm64",
            "darwin_arm64",
            "a480d8593acd8215b22402cf0f3f88b01dcd3610c63b5391db640f7767e62104",
        ),
    ],
)
def test_pins_the_release_value_of_each_system(
    box: GitleaksBox, name: str, machine: str, asset: str, sha256: str
) -> None:
    box.system(name, machine)
    done = box.run()
    url = (box.folder / "urls").read_text().strip()
    assert url.endswith(f"/v8.18.4/gitleaks_8.18.4_{asset}.tar.gz")
    assert f"expected {sha256}" in done.stderr


def test_uses_shasum_where_sha256sum_is_missing(
    box: GitleaksBox,
) -> None:
    (box.bin / "sha256sum").unlink()
    box.add_tool(
        "shasum", f'#!/bin/sh\n[ "$*" = "-a 256" ] && exec {box.sha256sum}\nexit 1\n'
    )
    assert "checksum mismatch" in box.run().stderr
    done = box.run(box.trusting_copy())
    assert done.returncode == 0, done.stderr


def test_stops_without_a_checksum_tool(box: GitleaksBox) -> None:
    (box.bin / "sha256sum").unlink()
    done = box.run(box.trusting_copy())
    assert done.returncode != 0
    assert "neither sha256sum nor shasum is installed" in done.stderr
    assert not box.cache.exists()
    assert not (box.folder / "urls").exists()


def test_survives_a_failing_download_of_another_commit(
    box: GitleaksBox,
) -> None:
    script = box.trusting_copy()
    other = subprocess.Popen(
        ["/bin/bash", script], env=box.env("held"), stderr=subprocess.PIPE, text=True
    )
    try:
        for _ in range(200):
            if (box.folder / "held").exists():
                break
            time.sleep(0.05)
        assert not (box.cache / "gitleaks").exists()
        done = box.run(script)
        assert done.returncode == 0, done.stderr
    finally:
        (box.folder / "go").touch()
        _, error = other.communicate(timeout=20)
    assert other.returncode != 0 and "download failed" in error
    folders = {Path(o).parent for o in (box.folder / "outs").read_text().splitlines()}
    assert len(folders) == 2
    assert box.cached() == ["gitleaks"]
    assert box.run(script).stdout.strip().startswith("ran: protect")
