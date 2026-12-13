# StarV AI

StarV is a personal AI assistant with a desktop interface, local language-model inference, and modular agent tools. The repository includes conversation and task orchestration, permission controls, memory and knowledge modules, and optional Ollama integration.

## Features

- Desktop sign-in and assistant interface built with Python's Tkinter
- Local PyTorch model inference; the inference engine defaults to CPU
- Multiple StarV model and tokenizer versions under `ai_core/`
- Agent orchestration, conversation context, memory, knowledge retrieval, and research modules
- Permission and security components
- Optional connection to a locally running Ollama server

## Requirements

- Python 3.10 or newer
- Git and Git LFS (model weights are stored using Git LFS)
- PyTorch for local model inference
- Tkinter, usually included with Python on Windows and macOS

The repository currently has no root-level pinned Python requirements file. Additional optional integrations may require their own dependencies.

## Clone and download model files

```bash
git lfs install
git clone https://github.com/nithish-173/StarV-AI.git
cd StarV-AI
git lfs pull
```

`git lfs pull` downloads the model binaries referenced by LFS pointers. Without it, model files may be small pointer text files rather than usable weights.

## Install and launch

Create a virtual environment and install PyTorch:

```bash
python -m venv .venv
```

Activate it, then install PyTorch using the command recommended for your operating system and hardware at [pytorch.org](https://pytorch.org/get-started/locally/). On Windows PowerShell, activate with:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Launch the desktop app from the repository root:

```bash
python main.py
```

The first launch opens the sign-in flow. The application stores account and session data locally under `security/`; do not commit personal account data.

## Optional Ollama backend

StarV also contains an Ollama client for connecting to an Ollama server running locally. Install and start Ollama separately, then configure the endpoint and model if needed:

```text
STARV_OLLAMA_HOST=http://127.0.0.1:11434
STARV_OLLAMA_MODEL=qwen3:4b
```

The default host is `http://127.0.0.1:11434`. The selected model must be available in your local Ollama installation. Local PyTorch inference remains the default unless the Ollama backend is selected in the application configuration.

## Repository map

| Path | Purpose |
|---|---|
| `main.py` | Desktop application launcher |
| `ui/` | Tkinter authentication and assistant interface |
| `ai_core/` | Model architectures, tokenizers, inference, and model assets |
| `agent/` | Agent execution, planning, verification, and recovery |
| `orchestrator/` | Assistant task orchestration |
| `memory/`, `knowledge/`, `learning/` | Memory, retrieval, and learning components |
| `permissions/`, `security/` | Permission controls and authentication/security logic |
| `web/`, `web_research/` | Web-facing components and research helpers |

## Model files and Git LFS

PyTorch `.pt` files are tracked with Git LFS. Keep LFS installed when cloning, pulling, or contributing model files. Do not commit credentials, private datasets, or locally generated account/session files.

## Contributing

Issues and pull requests are welcome. Please include the Python version, operating system, model/backend selected, and relevant error output when reporting a problem.

## Author

Created by [Nithish Kumar](https://github.com/nithish-173).
