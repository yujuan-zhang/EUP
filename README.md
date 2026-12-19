# EUP: protein ubiquitination site prediction

Code for the paper:

> Junhao Liu, Zeyu Luo, Rui Wang, Xin Li, Yawen Sun, Zongqing Chen, Yu-Juan Zhang. **EUP: Enhanced cross-species prediction of ubiquitination sites via a conditional variational autoencoder network based on ESM2.** *PLOS Computational Biology* 21(7): e1013268 (2025). https://doi.org/10.1371/journal.pcbi.1013268

This repo is the Flask web app behind https://eup.stoichioomics.com.

## Setup

Python 3.10. The production server uses [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
```

`requirements-lock.txt` pins the exact versions running in production; `requirements.txt` is the older original list.

## ESM2 model (not in this repo, ~11 GB)

```bash
.venv/bin/huggingface-cli download facebook/esm2_t36_3B_UR50D \
  --local-dir model/ESM2_3B/esm2_t36_3B_UR50D
```

The trained model weights (`model/*.pth`, `model_weights/*.pth`) are not in this repo yet.

## Run

```bash
./run.sh   # gunicorn on 127.0.0.1:5000, one worker (the model lives in memory)
```

`SECRET_KEY` comes from `EUP_SECRET_KEY`, or a random `.secret_key` file created on first start (never commit it).

The `Dockerfile` is an old one that is not used in production.
