# GPU Inference Server

OpenAI-compatible LLM inference API powered by [vLLM](https://github.com/vllm-project/vllm) and [Ray Serve](https://docs.ray.io/en/latest/serve/index.html). Default model: `microsoft/phi-4`.

## Requirements

- Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- GPU with enough VRAM (phi-4 needs ~28 GiB at float16)
- HuggingFace token (only if downloading gated models)

---

## Quick Start (Docker)

### 1. Build the image

```bash
docker build -t gpu-inference .
```

### 2. Run the server

```bash
docker run --gpus all \
  -e CUDA_VISIBLE_DEVICES=0 \
  -v ~/models:/models \
  -p 8000:8000 \
  --name gpu-inference-server \
  gpu-inference
```

> The container will first download the model weights, then start the server on port 8000.

To run in the background (detached):

```bash
docker run --gpus all \
  -e CUDA_VISIBLE_DEVICES=0 \
  -v ~/models:/models \
  -p 8000:8000 \
  --name gpu-inference-server \
  -d \
  gpu-inference
```

### 3. Check logs (detached mode)

```bash
docker logs -f gpu-inference-server
```

### 4. Stop the server

```bash
docker stop gpu-inference-server
```

### 5. Remove the container

```bash
docker rm gpu-inference-server
# or stop and remove in one command:
docker rm -f gpu-inference-server
```

---

## GPU Selection

By default the Dockerfile sets `CUDA_VISIBLE_DEVICES=1`. Override at runtime with `-e`:

| GPU to use | Flag |
|---|---|
| GPU 0 | `-e CUDA_VISIBLE_DEVICES=0` |
| GPU 1 | `-e CUDA_VISIBLE_DEVICES=1` |
| Both (tensor parallel) | `-e CUDA_VISIBLE_DEVICES=0,1 -e TENSOR_PARALLEL_SIZE=2` |

Check free memory before choosing:

```bash
nvidia-smi --query-gpu=index,name,memory.free,memory.used --format=csv
```

---

## Configuration

All settings can be overridden via environment variables (`-e` flags or a `.env` file).

| Variable | Default | Description |
|---|---|---|
| `MODEL_ID` | `microsoft/phi-4` | HuggingFace model ID |
| `MODEL_DIR` | `/models/phi-4` | Local path to model weights |
| `HF_TOKEN` | _(empty)_ | HuggingFace token for gated models |
| `CUDA_VISIBLE_DEVICES` | `1` | Which GPU(s) to use |
| `TENSOR_PARALLEL_SIZE` | `1` | Number of GPUs for tensor parallelism |
| `PIPELINE_PARALLEL_SIZE` | `1` | Number of GPUs for pipeline parallelism |
| `GPU_MEMORY_UTILIZATION` | `0.90` | Fraction of GPU memory to use (0.0–1.0) |
| `MAX_MODEL_LEN` | `16384` | Maximum context length in tokens |
| `MAX_TOKENS` | `4096` | Default max tokens per response |
| `TEMPERATURE` | `0.6` | Sampling temperature |
| `TOP_P` | `0.95` | Top-p nucleus sampling |
| `TOP_K` | `20` | Top-k sampling |

Example with overrides:

```bash
docker run --gpus all \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e GPU_MEMORY_UTILIZATION=0.85 \
  -e MODEL_ID=Qwen/Qwen2.5-14B-Instruct \
  -e MODEL_DIR=/models/qwen2.5-14b \
  -e HF_TOKEN=hf_your_token_here \
  -v ~/models:/models \
  -p 8000:8000 \
  -d --name gpu-inference-server \
  gpu-inference
```

---

## API Usage

### Health check

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "model": "microsoft/phi-4"}
```

### Chat completion

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "microsoft/phi-4",
    "messages": [{"role": "user", "content": "Explain quantum computing in one paragraph."}]
  }'
```

### Streaming response

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "microsoft/phi-4",
    "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
    "stream": true
  }'
```

### Using with OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="microsoft/phi-4",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

---

## Dev Container (VS Code)

Open this repo in VS Code and click **Reopen in Container**. The dev container:
- Mounts GPUs (`--gpus all`)
- Forwards port 8000
- Installs dev dependencies automatically

Then start the server directly (no Docker needed inside the container):

```bash
# Start
CUDA_VISIBLE_DEVICES=0 python scripts/start_server.py

# With custom settings
CUDA_VISIBLE_DEVICES=0 GPU_MEMORY_UTILIZATION=0.85 python scripts/start_server.py
```

Stop with `Ctrl+C`.

---

## Running Tests

Tests use a mocked engine — no GPU required:

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

---

## Troubleshooting

**`ValueError: Free memory ... is less than desired GPU memory utilization`**

Another process is using the GPU. Check free memory:
```bash
nvidia-smi
```
Then either switch GPU with `CUDA_VISIBLE_DEVICES=0` or lower memory usage:
```bash
-e GPU_MEMORY_UTILIZATION=0.75
```

**Find what is consuming GPU memory (run on host):**
```bash
nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv
ps -p <pid> -o pid,user,cmd
```

**Stop a container consuming GPU memory:**
```bash
docker ps         # find container ID
docker stop <id>
```

**Image disk usage**

```bash
docker system df -v          # full breakdown
docker image rm gpu-inference  # remove the image (stops disk usage)
```
