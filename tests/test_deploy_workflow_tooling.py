"""The deploy workflow skips release, build and GitOps for non-image changes only (#30)."""

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "deploy.yml"

# Mirrors `non_image_paths` in config/sensitive-paths.json of the umbrella repository
# (PetroSa2/petrosa). Change both together.
NON_IMAGE_PATHS = ["**/*.md", "docs/**", "tests/**", ".github/**"]


def _deploy() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return data


def _image_filter() -> list[str]:
    step = next(
        s
        for s in _deploy()["jobs"]["detect-changes"]["steps"]
        if s.get("id") == "filter"
    )
    assert step["with"]["predicate-quantifier"] == "every"
    patterns: list[str] = yaml.safe_load(step["with"]["filters"])["image"]
    return patterns


def _glob(pattern: str) -> "re.Pattern[str]":
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(out + r"\Z")


def _is_image(path: str, patterns: list[str]) -> bool:
    # "every" quantifier: a file counts when it matches all patterns.
    return all(
        bool(_glob(p.lstrip("!")).match(path)) != p.startswith("!") for p in patterns
    )


def test_image_filter_negations_equal_pinned_non_image_paths() -> None:
    patterns = _image_filter()
    assert patterns[0] == "**"
    assert all(p.startswith("!") for p in patterns[1:])
    assert [p[1:] for p in patterns[1:]] == NON_IMAGE_PATHS


def test_release_build_and_gitops_wait_on_the_image_filter() -> None:
    jobs = _deploy()["jobs"]
    assert jobs["detect-changes"]["outputs"]["image"]
    release = jobs["create-release"]
    assert release["needs"] == "detect-changes"
    assert release["if"] == "needs.detect-changes.outputs.image == 'true'"
    # build and GitOps depend on the release without always(), so they skip with it,
    # and also when detect-changes or create-release fail
    assert "create-release" in jobs["build-and-push"]["needs"]
    assert "if" not in jobs["build-and-push"]
    assert "create-release" in jobs["gitops-update"]["needs"]
    assert "always()" not in jobs["gitops-update"]["if"]
    # this repository has no notify or cleanup job to adapt
    assert set(jobs) == {
        "detect-changes",
        "create-release",
        "build-and-push",
        "gitops-update",
    }


def test_image_upload_uses_unique_candidate_and_guarded_release() -> None:
    build = _deploy()["jobs"]["build-and-push"]
    steps = build["steps"]
    build_step = next(
        s for s in steps if s.get("name") == "Build and Push Docker Image"
    )
    guard_step = next(
        s for s in steps if s.get("name") == "Guard and promote release image tag"
    )
    version = "${{ needs.create-release.outputs.version }}"

    assert build["concurrency"]["group"] == f"llm-gateway-image-{version}"
    assert build["concurrency"]["cancel-in-progress"] is False
    assert build["permissions"] == {"contents": "read"}
    assert guard_step["with"]["image"] == (
        "${{ secrets.DOCKERHUB_USERNAME }}/petrosa-llm-gateway"
    )
    assert (
        guard_step["with"]["registry-username"] == "${{ secrets.DOCKERHUB_USERNAME }}"
    )
    assert guard_step["with"]["registry-token"] == "${{ secrets.DOCKERHUB_TOKEN }}"
    # the guard runs by default (only after earlier steps succeed) and cannot be skipped over
    assert "if" not in guard_step
    assert "continue-on-error" not in guard_step
    assert build_step["with"]["push"] is True
    assert build_step["with"]["tags"] == (
        "${{ secrets.DOCKERHUB_USERNAME }}/petrosa-llm-gateway:"
        "candidate-${{ github.run_id }}-${{ github.run_attempt }}"
    )
    assert guard_step["uses"] == (
        "PetroSa2/petrosa-shared-workflows/.github/actions/guard-image-tag@"
        "68fa42367544558a8b776e03487309a3858f43f2"
    )
    assert (
        guard_step["with"]["candidate-tag"]
        == "candidate-${{ github.run_id }}-${{ github.run_attempt }}"
    )
    assert (
        guard_step["with"]["target-tag"]
        == "${{ needs.create-release.outputs.version }}"
    )
    assert steps.index(build_step) < steps.index(guard_step)
    assert "create-release" in _deploy()["jobs"]["gitops-update"]["needs"]


def test_no_step_can_promote_after_a_failed_guard() -> None:
    build = _deploy()["jobs"]["build-and-push"]
    steps = build["steps"]
    guard = next(
        i for i, s in enumerate(steps) if "guard-image-tag" in s.get("uses", "")
    )
    # steps after the guard: none may run on failure or push any tag (no `latest`)
    for step in steps[guard + 1 :]:
        cond = str(step.get("if", ""))
        assert not re.search(r"always\(\)|failure\(\)|cancelled\(\)", cond), step
        assert "continue-on-error" not in step, step
    assert steps[guard + 1 :] == []
    # nothing before the guard may publish the version tag or latest
    for step in steps[:guard]:
        assert "latest" not in str(step.get("with", {}).get("tags", "")), step
        assert "imagetools" not in str(step.get("run", "")), step
    assert "latest" not in WORKFLOW.read_text(encoding="utf-8").replace(
        "ubuntu-latest", ""
    )
    # the job must not skip past a failed guard to the GitOps pin
    assert _deploy()["jobs"]["gitops-update"]["needs"] == [
        "build-and-push",
        "create-release",
    ]
    assert "if" in _deploy()["jobs"]["gitops-update"]


def test_changed_file_table() -> None:
    patterns = _image_filter()
    deploys = [
        "gateway/entrypoint.py",
        "gateway/hooks/scheduler.py",
        "config/litellm_config.yaml",
        "config/scheduling.yaml",
        "requirements-image.txt",
        "requirements.txt",
        "Dockerfile",
        ".dockerignore",
        "pyproject.toml",
        "scripts/smoke.sh",
        "Makefile",
        "README.markdown",
    ]
    skips = [
        "README.md",
        "AGENTS.md",
        "docs/a/b.md",
        "docs/diagram.png",
        "tests/test_x.py",
        "tests/mock_provider.py",
        ".github/workflows/deploy.yml",
        "gateway/NOTES.md",
    ]
    for path in deploys:
        assert _is_image(path, patterns), path
    for path in skips:
        assert not _is_image(path, patterns), path
    # A push is image when any changed file is an image file (mixed push).
    assert any(
        _is_image(p, patterns) for p in ["tests/test_x.py", "gateway/entrypoint.py"]
    )


def _copy_sources() -> list[str]:
    sources = []
    for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if (
            not parts
            or parts[0] != "COPY"
            or any(p.startswith("--from") for p in parts)
        ):
            continue
        args = [p for p in parts[1:] if not p.startswith("--")]
        sources.extend(args[:-1])
    return sources


def _image_context() -> list[str]:
    """The paths `.dockerignore` lets into the build context (`*` then `!path` entries)."""
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "*" in lines
    return [line[1:] for line in lines if line.startswith("!")]


def test_every_dockerfile_copy_input_still_triggers() -> None:
    patterns = _image_filter()
    sources = _copy_sources()
    assert {"requirements-image.txt", "gateway/"} <= set(sources)
    assert "config/litellm_config.yaml" in sources
    for src in sources:
        probe = src + "x.py" if src.endswith("/") else src
        assert _is_image(probe, patterns), src


def test_every_path_the_build_context_lets_in_still_triggers() -> None:
    patterns = _image_filter()
    context = _image_context()
    # the Dockerfile copies exactly what the context lets in
    assert {p.rstrip("/") for p in context} == {s.rstrip("/") for s in _copy_sources()}
    for entry in context:
        probe = entry + "x.py" if entry.endswith("/") else entry
        assert _is_image(probe, patterns), entry
    # and the files that define the image are inputs too
    for path in ("Dockerfile", ".dockerignore"):
        assert _is_image(path, patterns), path
