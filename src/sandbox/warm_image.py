"""A Go image with Go's build cache filled from the base commit's packages, so no machine compiles the dependencies
itself. A cold cache costs each machine a gigabyte of disk and its first builds: with 48 agents building at once on one
box, single `go build` calls took up to eight minutes (hetero_condemned_0, 2026-12-16).

    tag = warm_image("cbswe-flipt-02e2:native")     # "cbswe-flipt-02e2:native-warm", built once per base image

The cache holds compiled packages and vet's results of the base commit: the build runs `go test -count=1`, which keeps
no test result, so a later `go test` still runs its tests. The working tree is checked unchanged by the build and the
build has no network. SWE runs use it (swe_sandbox.ensure_images). A replay of a run from before that takes it with
`python -m src replay --warm-image`: the image is then not the run's own, which a command that reads the cache itself
can show (du of ~/.cache, go clean, go build -x), and replay.json says so beside the base image's id.
"""
from __future__ import annotations

from src.sandbox.docker_images import docker, image_id, image_labels, recipe_sha256

LABEL = "replay.warm.recipe_sha256"
"""The label holding the sha256 of the recipe and the base image's id: a build happens when it differs."""
SUFFIX = "-warm"
RECIPE = """# {base} with Go's build cache filled (src/sandbox/warm_image.py)
FROM {base}
RUN cd {workdir} && git status --porcelain > /tmp/.before && (go build ./... ; go test -count=1 -run '^$' ./... \
>/dev/null 2>&1; go vet ./... >/dev/null 2>&1; true) \\
    && git status --porcelain > /tmp/.after && cmp /tmp/.before /tmp/.after && rm -f /tmp/.before /tmp/.after \\
    && du -sm /root/.cache/go-build
"""
"""The build: compile every package and every test binary of the tree and vet them, fail if the tree changed."""


def warm_tag(base: str) -> str:
    """The derived image's tag: the base's tag with SUFFIX ("repo:native" -> "repo:native-warm")."""
    repo, _, tag = base.rpartition(":") if ":" in base.rsplit("/", 1)[-1] else (base, "", "latest")
    return f"{repo}:{tag}{SUFFIX}"


def recipe(base: str, workdir: str = "/app") -> bytes:
    return RECIPE.format(base=base, workdir=workdir).encode()


def warm_image(base: str, workdir: str = "/app", log=print) -> str:
    """The warm image of `base`, built (with no network) when missing or built from another recipe or base; returns
    its tag. A base that is itself a warm image comes back as it is. RuntimeError when the base is not on this host or the
    build fails."""
    base_id = image_id(base)
    if not base_id:
        raise RuntimeError(f"the image {base} is not on this host")
    if LABEL in (image_labels(base) or {}):
        return base
    tag, body = warm_tag(base), recipe(base, workdir)
    sha = recipe_sha256(body, base_id.encode())
    if (image_labels(tag) or {}).get(LABEL) != sha:
        log(f"building {tag} from {base}")
        done = docker("build", "--network", "none", "-t", tag, "--label", f"{LABEL}={sha}", "-", stdin=body,
                      check=False)
        if done.returncode != 0:
            raise RuntimeError(f"the warm build of {base} failed: {done.stderr.decode(errors='replace')[-1500:]}")
    return tag


def described(base: str, tag: str, recorded: str | None) -> dict:
    """replay.json's image for a replay on the warm image: the warm image, and the base the run used."""
    base_id, warm = image_id(base), image_id(tag)
    return {"tag": tag, "id": warm, "run_id": recorded, "own": False, "derived": "warm Go build cache",
            "base": {"tag": base, "id": base_id, "own": bool(base_id) and base_id == recorded}}
