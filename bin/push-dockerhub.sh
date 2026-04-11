#!/usr/bin/env bash
set -euo pipefail

# Build and push multi-arch images (linux/amd64 + linux/arm64) for this app.
# Usage:
#   export DOCKERHUB_USER=isammalik   # optional if we can read it from your Docker config
#   ./bin/push-dockerhub.sh
#
# Optional overrides:
#   DOCKER_IMAGE_PREFIX default: khadija-autoscaling
#   BUILDX_BUILDER        default: khadija-multiarch

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

: "${DOCKER_IMAGE_PREFIX:=khadija-autoscaling}"
: "${BUILDX_BUILDER:=khadija-multiarch}"

detect_dockerhub_user() {
  if [[ -n "${DOCKERHUB_USER:-}" ]]; then
    printf '%s' "$DOCKERHUB_USER"
    return 0
  fi

  local cfg="${HOME}/.docker/config.json"
  [[ -f "$cfg" ]] || return 1

  local u
  u="$(read_hub_user_cred_helpers "$cfg" || true)"
  [[ -n "$u" ]] && { printf '%s' "$u"; return 0; }

  u="$(read_hub_user_creds_store "$cfg" || true)"
  [[ -n "$u" ]] && { printf '%s' "$u"; return 0; }

  u="$(read_hub_user_auths "$cfg" || true)"
  [[ -n "$u" ]] && { printf '%s' "$u"; return 0; }

  return 1
}

read_hub_user_cred_helpers() {
  local cfg="$1"
  python3 - "$cfg" <<'PY'
import json, shutil, subprocess, sys

path = sys.argv[1]
try:
    cfg = json.load(open(path))
except OSError:
    raise SystemExit(1)

helpers = cfg.get("credHelpers") or {}
candidates = []
for url, helper in helpers.items():
    if (
        "docker.io" in url
        or "hub.docker.com" in url
        or url
        in (
            "https://index.docker.io/v1/",
            "https://index.docker.io/v1",
        )
    ):
        candidates.append((url, helper))

for url, helper in candidates:
    exe = shutil.which(f"docker-credential-{helper}")
    if not exe:
        continue
    proc = subprocess.run(
        [exe, "get"],
        input=json.dumps({"ServerURL": url}),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        continue
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        continue
    user = (data.get("Username") or "").strip()
    if user:
        print(user)
        raise SystemExit(0)
raise SystemExit(1)
PY
}

read_hub_user_creds_store() {
  local cfg="$1"
  python3 - "$cfg" <<'PY'
import json, shutil, subprocess, sys

path = sys.argv[1]
try:
    cfg = json.load(open(path))
except OSError:
    raise SystemExit(1)

store = (cfg.get("credsStore") or "").strip()
if not store:
    raise SystemExit(1)

exe = shutil.which(f"docker-credential-{store}")
if not exe:
    raise SystemExit(1)

for url in (
    "https://index.docker.io/v1/",
    "https://index.docker.io/v1",
    "registry-1.docker.io",
):
    proc = subprocess.run(
        [exe, "get"],
        input=json.dumps({"ServerURL": url}),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        continue
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        continue
    user = (data.get("Username") or "").strip()
    if user:
        print(user)
        raise SystemExit(0)
raise SystemExit(1)
PY
}

read_hub_user_auths() {
  local cfg="$1"
  python3 - "$cfg" <<'PY'
import base64, json, sys

path = sys.argv[1]
try:
    cfg = json.load(open(path))
except OSError:
    raise SystemExit(1)

auths = cfg.get("auths") or {}
urls = [
    "https://index.docker.io/v1/",
    "https://index.docker.io/v1",
    "index.docker.io",
    "docker.io",
    "registry-1.docker.io",
]

for url in urls:
    entry = auths.get(url)
    if not entry:
        continue
    auth = entry.get("auth")
    if not auth:
        continue
    try:
        decoded = base64.b64decode(auth).decode("utf-8", errors="replace")
        user = decoded.split(":", 1)[0].strip()
        if user:
            print(user)
            raise SystemExit(0)
    except (ValueError, UnicodeDecodeError):
        pass
raise SystemExit(1)
PY
}

if [[ -z "${DOCKERHUB_USER:-}" ]]; then
  if ! DOCKERHUB_USER="$(detect_dockerhub_user)"; then
    echo "error: set DOCKERHUB_USER to your Docker Hub namespace (username or org)." >&2
    echo "  export DOCKERHUB_USER=isammalik" >&2
    exit 1
  fi
  export DOCKERHUB_USER
fi

echo "Using Docker Hub user: ${DOCKERHUB_USER}"
echo "Image prefix: ${DOCKER_IMAGE_PREFIX}"

if ! docker buildx inspect "$BUILDX_BUILDER" >/dev/null 2>&1; then
  docker buildx create --name "$BUILDX_BUILDER" --driver docker-container --use
else
  docker buildx use "$BUILDX_BUILDER"
fi
docker buildx inspect --bootstrap >/dev/null

ML_TAG="${DOCKERHUB_USER}/${DOCKER_IMAGE_PREFIX}-ml-api:latest"
WEB_TAG="${DOCKERHUB_USER}/${DOCKER_IMAGE_PREFIX}-rails-app:latest"

echo "Building + pushing ${ML_TAG} ..."
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  --push \
  --provenance=false \
  -f Dockerfile.ml \
  -t "$ML_TAG" \
  .

echo "Building + pushing ${WEB_TAG} ..."
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  --push \
  --provenance=false \
  -f Dockerfile \
  -t "$WEB_TAG" \
  .

echo "Push complete."
echo "Set each repository to Public on Docker Hub so anonymous pulls work:"
echo "  https://hub.docker.com/repository/docker/${DOCKERHUB_USER}/${DOCKER_IMAGE_PREFIX}-ml-api/settings"
echo "  https://hub.docker.com/repository/docker/${DOCKERHUB_USER}/${DOCKER_IMAGE_PREFIX}-rails-app/settings"
echo "(Visibility → Public)"
