# CPU setup notes (Fedora + uv)

This project is configured for CPU-only execution in a `uv` virtual environment.

## Environment

- Python: `3.9` (pinned in `.python-version`)
- Virtual env: `.venv`

## Install with `pyproject.toml`

```bash
uv python install 3.9
uv venv --python 3.9 .venv
uv sync --python 3.9
```

## Fedora runtime compatibility fix

On this machine, `onnxruntime` required clearing the executable-stack flag on its native objects:

```bash
source .venv/bin/activate
for so in .venv/lib/python3.9/site-packages/onnxruntime/capi/*.so .venv/lib/python3.9/site-packages/onnxruntime/capi/*.so.*; do
  [ -f "$so" ] && patchelf --clear-execstack "$so"
done
```

## Run

```bash
source .venv/bin/activate
python run_cpu_openvino.py "an apple, 4k" --steps 30 --output-dir output
# or
uv run python run_cpu_openvino.py "an apple, 4k" --steps 30 --output-dir output
```
