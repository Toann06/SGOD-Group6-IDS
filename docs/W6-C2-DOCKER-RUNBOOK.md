# W6 C2 - Docker Runbook

## 1. Purpose

Record the current Docker setup and verification procedure for W6 C2.

## 2. Current configuration

- Compose file: compose.yaml
- Dockerfile: infrastructure/Dockerfile
- Docker base image: python:3.9-slim
- Local verification environment: Python 3.13.18
- Docker execution has not yet been verified for W6.

## 3. Preflight

Run from the repository root:

    docker --version
    docker compose version
    docker compose config

Review infrastructure/Dockerfile, requirements.txt, and compose.yaml before building.

## 4. Build and start

    docker compose build
    docker compose up -d
    docker compose ps

The current Dockerfile uses a generic project-ready command, not a W6 FL server entrypoint. These commands do not execute a federated learning round.

## 5. Run a round with audit logging

After actual client data and experiment configuration are available, run:

    python .\scripts\w05_b3\run_local_round.py --train-root CLIENT_TRAIN_ROOT --output-dir .\artifacts\w06 --round-log .\artifacts\w06\fl_rounds.jsonl

Replace CLIENT_TRAIN_ROOT with the actual client training-data directory.

## 6. Verification status

- Targeted C2 tests: 45 passed.
- Docker build and runtime: not verified for W6.
- Real-data container round: not run.
- Multi-node reconnect: not verified.

Do not report Docker deployment or real-data FL execution as completed until these checks have passed.
