# Shesh (Sheshnag) 🐍

An Ollama-like local CLI and API server for running Mamba, Jamba, and Hugging Face Transformer language models directly on your machine. 

`shesh` gives you a clean command-line interface to pull, manage, and chat with state-of-the-art models. Plus, it features a background daemon that keeps models loaded in memory to eliminate cold-start loading times, custom configuration via `Modelfiles`, and 4-bit/8-bit quantization support.

```
███████╗██╗  ██╗███████╗███████╗██╗  ██╗███╗   ██╗ █████╗  ██████╗ 
██╔════╝██║  ██║██╔════╝██╔════╝██║  ██║████╗  ██║██╔══██╗██╔════╝ 
███████╗███████║█████╗  ███████╗███████║██╔██╗ ██║███████║██║  ███╗
╚════██║██╔══██║██╔══╝  ╚════██║██╔══██║██║╚██╗██║██╔══██║██║   ██║
███████║██║  ██║███████╗███████║██║  ██║██║ ╚████║██║  ██║╚██████╔╝
╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝ ╚═════╝ 
```

---

## Why Shesh?

*   ⚡ **Instant Chat (API Daemon)**: Avoid waiting 20+ seconds for Hugging Face and PyTorch to load a model every time you run a query. Start the `shesh serve` daemon in the background to keep your active model loaded in RAM/VRAM.
*   🐍 **Mamba & Jamba First**: Built with native support for State Space Models (SSM) like Mamba. If a model doesn't load through the standard Transformers path, it falls back to native Mamba kernels seamlessly.
*   ⚙️ **Modelfiles**: Create customized model variants by setting custom system prompts and generation parameters (like temperature, top-p, and max tokens) using a simple `Modelfile`.
*   📉 **Low VRAM Quantization**: Run larger models (e.g., Llama-3 8B, Phi-3, or large Mamba variants) on consumer GPUs with 4-bit and 8-bit quantization.
*   🎭 **Native Chat Templates**: Automatically respects and formats chat prompts using the model's native `apply_chat_template()`, guaranteeing the model behaves exactly as its creators intended.

---

## Installation

Create and activate a virtual environment, then install the package using `pip`:

### 1. From a local folder (Development)

```powershell
# Create and activate environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # On Windows
source .venv/bin/activate      # On Linux/macOS

# Install the core runner (automatically installs torch, transformers, etc.)
python -m pip install -e .

# Or install with API daemon and quantization support
python -m pip install -e ".[api,quant]"
```

### 2. Directly from GitHub (Remote install)

You can install `shesh` directly into any Python environment without cloning the repository first:

```powershell
# Install core package
python -m pip install git+https://github.com/username/Mamba_CLI.git

# Install with API daemon and quantization support
python -m pip install "sheshnag[api,quant] @ git+https://github.com/username/Mamba_CLI.git"
```

### Optional: Native Mamba Kernels (CUDA/Linux)

If you are running on a Linux or GPU-equipped Windows setup and want to use native Mamba checkpoints (without Hugging Face wrappers), install the optional `mamba` extra:

```powershell
python -m pip install -e ".[mamba]"
```

> [!NOTE]
> Installing native Mamba requirements (`mamba-ssm` and `causal-conv1d`) can be platform-sensitive. On Windows, the easiest and most reliable path is using Hugging Face-compatible Mamba checkpoints (e.g., `state-spaces/mamba-130m-hf`) which run smoothly through the Transformers backend.

---

## Quick Start

### 1. Register or Download a Model
Pull any causal language model from Hugging Face or register a local model directory:

```powershell
# Pull and register a Hugging Face Mamba model
shesh pull state-spaces/mamba-130m-hf --alias mamba-130m

# Pull a larger model with 4-bit quantization (requires bitsandbytes)
shesh pull microsoft/Phi-3-mini-4k-instruct --alias phi-3 --4bit

# Register a model from a local folder on your disk
shesh pull C:\models\custom-fine-tune --alias my-model
```

### 2. Check Your Registry
List the models you have registered:

```powershell
shesh list
```

```text
NAME         BACKEND      SOURCE
------------------------------------------------------------
mamba-130m   mamba        state-spaces/mamba-130m-hf
phi-3        transformer  microsoft/Phi-3-mini-4k-instruct
```

### 3. Start Chatting
Start an interactive chat session:

```powershell
shesh chat phi-3
```

Or run a single prompt and output the response directly to your terminal:

```powershell
shesh run mamba-130m "Give me a quick 3-word slogan for an AI snake CLI."
```

---

## Going Pro: The REST API & Background Daemon

Tired of waiting for the model weights to load every single time you hit Enter? Run the `shesh` daemon!

### Starting the Daemon
In a separate terminal, start the local REST API server:

```powershell
shesh serve
```

> [!TIP]
> **Automatic Routing**: Once the background server is running on port `11434`, your CLI commands (`shesh chat` and `shesh run`) will automatically detect it and query the server. The server keeps the loaded model active in memory for **5 minutes** after the last request, making subsequent queries completely instant!

### API Endpoints

The API is fully compatible with standard requests:

#### `POST /api/chat`
Stream responses from a conversational history.

```powershell
curl -X POST http://localhost:11434/api/chat `
  -H "Content-Type: application/json" `
  -d '{
    "model": "mamba-130m",
    "messages": [
      {"role": "user", "content": "Hello! Introduce yourself."}
    ],
    "stream": true
  }'
```

#### `POST /api/generate`
Generate text for a single prompt.

```powershell
curl -X POST http://localhost:11434/api/generate `
  -H "Content-Type: application/json" `
  -d '{"model": "phi-3", "prompt": "Write a python function to check prime numbers."}'
```

#### `GET /api/tags`
Retrieve metadata about all registered models.

---

## Customizing Models with Modelfiles

You can design custom model personas with pre-defined system instructions, temperatures, or token limits—just like Ollama.

Create a file named `Modelfile` (no extension):

```text
# Modelfile
FROM phi-3
SYSTEM "You are a professional code auditor. Analyze user scripts and identify vulnerabilities. Keep answers concise."
PARAMETER temperature 0.2
PARAMETER max_new_tokens 512
```

Build the custom model:

```powershell
shesh create auditor -f Modelfile
```

Now, chat with your tailored persona instantly:

```powershell
shesh chat auditor
```

---

## CLI Reference

```text
usage: shesh [-h] [--version] {pull,create,serve,list,show,rm,run,chat} ...

subcommands:
  pull                Download or register a model from HF/local path
                      Options: --alias, --backend, --revision, --trust-remote-code, --4bit, --8bit
  create              Assemble a custom model from a Modelfile
                      Options: -f/--file
  serve               Start the FastAPI REST API daemon
                      Options: --host, --port
  list                List all currently registered models
  show                Show details/metadata of a specific model alias
  rm                  Deregister a model (use --delete-files to wipe weights)
  run                 Run a single prompt (streams response)
  chat                Start an interactive chat session
```

### Run/Chat Overrides
You can manually override generation settings on the fly when starting `run` or `chat`:

```powershell
shesh chat phi-3 --device cuda --dtype float16 --temperature 0.3 --max-new-tokens 500
```

---

## Model Registry & Storage

All metadata and downloaded files are stored under your user directory by default:
*   **Registry file**: `~/.shesh/models.json` (Stores alias mapping, system prompts, custom parameters)
*   **Model Weights cache**: `~/.shesh/models/` (Where Hugging Face snapshots are stored locally)

To store model files on another drive or folder, set the `SHESH_HOME` environment variable before running the CLI:

```powershell
$env:SHESH_HOME="D:\shesh_data"
```
