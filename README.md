# SRE Knowledge Assistant

LoRA fine-tuned + RAG powered DevOps/SRE assistant running on Qwen2.5-3B.

![Demo](screenshots/demo.png)

## What it does

A small 3B parameter model that answers SRE/DevOps questions accurately by combining two techniques:

- **LoRA (Low-Rank Adaptation)** — fine-tunes 0.96% of model parameters on SRE-specific Q&A data, teaching the model to respond like an experienced SRE engineer
- **RAG (Retrieval-Augmented Generation)** — searches a vector store of runbooks at query time, grounding answers in real documentation

Together they make a small model punch well above its weight: domain-tuned responses grounded in actual runbooks.

## Architecture

```
User Question
      |
      v
[RAG] Embed question --> Search ChromaDB --> Top 3 matching runbook chunks
      |
      v
[LLM] Qwen2.5-3B + LoRA adapter
      Input: retrieved context + question
      |
      v
Grounded, SRE-style answer
```

## Project structure

```
rag-lora-project/
├── data/
│   ├── sre_knowledge.json     # LoRA training data (SRE Q&A pairs)
│   └── runbooks.md            # RAG knowledge base (SRE runbooks)
├── scripts/
│   ├── train_lora.py          # LoRA fine-tuning script
│   ├── setup_rag.py           # Embed docs into ChromaDB
│   ├── app.py                 # FastAPI REST API
│   └── ui.py                  # Gradio web UI
├── screenshots/
│   └── demo.png
└── requirements.txt
```

## Setup

### Prerequisites

- Python 3.10+
- NVIDIA GPU with 16GB+ VRAM (T4, RTX 3090, etc.)
- CUDA 12.x

### Install

```bash
git clone https://github.com/ChihebBENCHEIKH1/rag-lora-sre-assistant.git
cd rag-lora-sre-assistant
pip install -r requirements.txt
```

### 1. Build the RAG vector store

```bash
cd scripts
python setup_rag.py
```

Chunks `data/runbooks.md` into pieces, embeds them with `all-MiniLM-L6-v2`, and stores vectors in ChromaDB.

### 2. Fine-tune with LoRA

```bash
python train_lora.py
```

Fine-tunes Qwen2.5-3B-Instruct on `data/sre_knowledge.json` using 4-bit quantization. Trains only 29.9M parameters (0.96%) in ~30 seconds on a T4 GPU. Saves the adapter to `models/sre-assistant-lora/`.

### 3. Run the UI

```bash
python ui.py
```

Opens a Gradio interface at `http://localhost:7860`. Toggle LoRA and RAG on/off to compare outputs.

### 3b. Or run the API

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "A pod keeps crashing with OOMKilled", "use_rag": true, "use_lora": true}'
```

## How LoRA + RAG compare

| Mode | What happens | Quality |
|------|-------------|---------|
| LoRA + RAG | Fine-tuned model + runbook context | Best — grounded and domain-tuned |
| RAG only | Base model + runbook context | Good — grounded but generic tone |
| LoRA only | Fine-tuned model, no context | Decent — SRE style but may hallucinate |
| Neither | Raw base model | Baseline for comparison |

## Tech stack

- **Base model**: Qwen2.5-3B-Instruct (4-bit quantized)
- **Fine-tuning**: LoRA via PEFT + TRL
- **Embeddings**: all-MiniLM-L6-v2
- **Vector store**: ChromaDB
- **Backend**: FastAPI
- **Frontend**: Gradio
- **Infra**: GCP Spot VM with T4 GPU (~$0.11/hr)
