# Predictive auto-scaling dashboard (Rails + ML API)

Rails8 application with a Flask service (`ml/serve_api.py`) that serves trained models from `ml/models/`. The dissertation pipeline lives in `ml/train_pipeline.py`.

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with Compose v2 and (for Hub pushes) [Buildx](https://docs.docker.com/build/buildx/)
- `RAILS_MASTER_KEY` — the contents of `config/master.key` for this app (never commit that file). Copy `.env.example` to `.env` and set the key, or export it in your shell.

## Run locally (build from this repo)

From this directory:

```bash
export RAILS_MASTER_KEY="$(cat config/master.key)"   # or paste the key
docker compose up --build
```

- Dashboard: [http://localhost:8080](http://localhost:8080) (Rails behind Thruster on port 80 in the container, mapped to **8080** on the host)
- ML API: [http://localhost:5001](http://localhost:5001/health)

Compose attaches a named volume to `/rails/storage` so SQLite production databases persist. On first boot, `bin/docker-entrypoint` runs `rails db:prepare` before `rails server`, so migrations run even when the volume hides files that were baked into the image.

## Run from Docker Hub (pre-built images)

Images are tagged `${DOCKERHUB_USER}/khadija-autoscaling-ml-api:latest` and `${DOCKERHUB_USER}/khadija-autoscaling-rails-app:latest`. For anonymous `docker pull`, each repository must be **Public** on Docker Hub (Settings → Visibility).

Example for namespace `isammalik`:

```bash
export DOCKERHUB_USER=isammalik
export RAILS_MASTER_KEY="$(cat config/master.key)"
docker compose -f docker-compose.hub.yml pull
docker compose -f docker-compose.hub.yml up
```

## Publish multi-arch images to Docker Hub

Log in with `docker login` (or Docker Desktop). Then:

```bash
export DOCKERHUB_USER=isammalik
./bin/push-dockerhub.sh
```

The script creates a `docker-container` Buildx builder if needed, then builds **linux/amd64** and **linux/arm64** with `--push` and `--provenance=false`. If `DOCKERHUB_USER` is omitted, it tries to infer your Hub username from `~/.docker/config.json` (`credHelpers`, then `credsStore`, then `auths`).

Override the image stem with `DOCKER_IMAGE_PREFIX` (default `khadija-autoscaling`).

After the first push, open the Settings URLs printed by the script and set **Visibility → Public** on both repositories so collaborators can pull without logging in.

## Python / training

Create a virtual environment (not required for Docker):

```bash
cd ml
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train_pipeline.py
```

Trained artefacts under `ml/models/` are intended to be versioned so `git clone` is enough for bind mounts or image copies—only `ml/venv/` and `__pycache__` are ignored.

## Licence / attribution

Dissertation work: Khadija Batool (University of East London). See `ml/train_pipeline.py` header for dataset and module references.
