# Models and runtime specification

## Hardware detection (`hardware.py`)

```python
@dataclass
class HardwareProfile:
    os: str                 # linux|darwin|windows
    arch: str               # x86_64|arm64
    cpu_cores: int
    ram_gb: float           # total
    ram_available_gb: float
    disk_free_gb: float     # on ~/.yoda
    gpus: list[GPU]         # name, vram_gb, vendor (nvidia|apple|amd), driver/cuda version
    apple_silicon: bool
```

- **NVIDIA:** use `pynvml` first, and fall back to parsing `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader`.
- **Apple Silicon:** `platform.machine()=="arm64"` on darwin. Unified memory is treated as VRAM = 0.75 × RAM.
- `YODA_FORCE_CPU=1` hides the GPUs, for testing and for user preference.

## Model catalog (`models/catalog.yaml`)

Each entry looks like this:

```yaml
- id: qwen2.5-7b
  family: qwen2.5
  params_b: 7.6
  ollama: qwen2.5:7b            # tag for ollama
  hf: Qwen/Qwen2.5-7B-Instruct-AWQ   # repo for vLLM
  quant: q4_K_M / AWQ-int4
  min_vram_gb: 6.5              # weights + KV cache at 8k ctx
  min_ram_gb: 8                 # for CPU inference
  disk_gb: 4.7
  context: 32768
  tool_calling: true
  agent_mode: auto              # auto|deep|fast: default harness mode
  quality: 4                    # 1..5 relative quality on SMB question set
  tok_s: {gpu: 60, cpu8: 6}     # rough decode speed estimates
```

Shipped entries:

| ID | Params | Use |
|---|---|---|
| `qwen2.5-0.5b` | 0.5B | Very low-end machines; fast path only |
| `qwen2.5-1.5b` | 1.5B | 8 GB CPU laptops; fast path |
| `qwen2.5-3b` | 3B | Default for CPU laptops with ≥ 16 GB RAM; deep mode works but is slow |
| `qwen2.5-7b` | 7B | Default on GPUs; auto mode |
| `qwen2.5-14b` | 14B | GPUs ≥ 12 GB (AWQ) or CPUs with ≥ 32 GB; best quality |
| `qwen2.5-coder-7b` | 7B | Alternative with strong SQL |
| `qwen3-4b`, `qwen3-8b` | 4B / 8B | Newer generation with hybrid thinking. Optional, and not the default until validated |

## Selection algorithm (`selector.py`)

```
if NVIDIA GPU with vram ≥ 8 GB:
    runtime = vllm if os == linux and (vllm installed or installable) else ollama
    model   = qwen2.5-7b           # user request: "if NVIDIA GPU → Qwen 7B"
elif NVIDIA GPU with 4 ≤ vram < 8:
    runtime = ollama ; model = qwen2.5-3b
elif apple_silicon:
    runtime = ollama ; model = qwen2.5-7b if ram ≥ 16 else qwen2.5-3b
else:  # CPU only
    runtime = ollama
    model = qwen2.5-3b if ram ≥ 16 else qwen2.5-1.5b if ram ≥ 8 else qwen2.5-0.5b
agent_mode = catalog[model].agent_mode    # fast for < 3B
```

The **user can override** anything:
- `yoda models use <id>`, or `--model <id>`;
- `config set model.runtime ollama`;
- any OpenAI-compatible endpoint, via `config set model.base_url http://host:port/v1` + `model.name`.

## Suggestions (`yoda models suggest`)

1. Every catalog model is scored for *fit*:
   - `fits` if the needed VRAM or RAM is ≤ 85 % of available;
   - `tight` if it is ≤ 100 %;
   - otherwise `too big`.
2. For each model that fits, it estimates tok/s (catalog value, scaled by cores or VRAM class) and the latency of a typical answer (about 300 output tokens + prompt processing).
3. The output table has these columns: model, fit, est. answer time, quality ★, disk, mode. Rows are marked **recommended** (the default pick), **lighter** (the next smaller model that fits, with its speed-up) and **heavier** (the best quality that still fits).
4. A tip is added when the machine is under load, i.e. available RAM < 50 % of total: "close apps or use `qwen2.5:1.5b` for 2× faster replies."

## Runtimes

### vLLM (GPU, Linux)

- **Install:** `uv venv ~/.yoda/runtimes/vllm --python 3.12`, then `uv pip install --python ~/.yoda/runtimes/vllm vllm`.
- **Serve:**
  ```
  ~/.yoda/runtimes/vllm/bin/vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
    --port 8011 --max-model-len 16384 --gpu-memory-utilization 0.85 \
    --enable-auto-tool-choice --tool-call-parser hermes --served-model-name qwen2.5-7b
  ```
  It is started as a background process with its PID in `~/.yoda/runtimes/vllm.pid` and logs in `~/.yoda/logs/vllm.log`. `yoda` starts it on demand and waits up to 180 s for `/v1/models` to answer.
- **Client:** `ChatOpenAI(base_url="http://127.0.0.1:8011/v1", api_key="local", model="qwen2.5-7b", temperature=0)`.

**Reuse first.** Before installing or starting anything, `setup`, `serve` and `doctor` probe localhost ports 8000–8020 and 8080 for an OpenAI-compatible `/v1/models` whose `root` (or id) matches the model's HF repo. When one is found, yoda adopts its URL and served name and saves them as `model.base_url` and `model.name`. A second copy of a 7B model would not fit next to the first one on a 16 GB GPU. Existing `vllm` binaries are found on PATH, in `~/vllm-env` and in `~/.venvs/vllm`.

### Ollama (CPU / fallback / macOS / Windows)

- **Install:**
  - Linux: `curl -fsSL https://ollama.com/install.sh | sh`. This needs sudo, so the command is shown to the user and they confirm or run it themselves;
  - macOS/Windows: print the download link.
- **Pull:** `ollama pull qwen2.5:3b`, with progress streamed through the REST API `/api/pull`.
- **Client:** `ChatOllama(model="qwen2.5:3b", base_url="http://127.0.0.1:11434", temperature=0, num_ctx=8192)`.

### OpenAI-compatible (manual)

Any `base_url` + `model` pair. This covers LM Studio, llama.cpp `llama-server`, or a shared office GPU box.

## Agent mode comes from evals

`agent_mode` is `fast` for models under 3B and `auto` for the rest. `auto` answers with the fixed NL→SQL loop
first and falls back to the deep agent when that loop finds no working query; reports always use the deep agent.
On the demo eval suite Qwen2.5-7B scored far higher with the loop than with the tool-calling agent (see
`evals-results.md`), so `deep` is no longer a default for any catalog model. `--deep`, `/fast` and
`model.agent_mode` still select it. Larger models (14B) have not been evaluated yet.

## Fine-tuned adapters

`yoda train` produces LoRA adapters under `~/.yoda/adapters/`. When `learn.adapter` names one for the active
model, yoda starts vLLM with `--enable-lora --lora-modules yoda-ft=<path>` and talks to the model as `yoda-ft`
if the server lists it. See `learning.md`.

## Tool-calling requirement

- Deep mode requires `tool_calling: true` in the catalog.
- At setup, a health check sends a single tool-call probe ("call `ping` with x=1"). If the model fails it, the mode is downgraded to `fast` and a warning is printed.
