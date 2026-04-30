"""
SRE Assistant — Gradio UI
LoRA + RAG powered DevOps/SRE knowledge assistant.
"""
import torch
import chromadb
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from sentence_transformers import SentenceTransformer

# --- Load models at startup ---
print("Loading base model (4-bit quantized)...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, "../models/sre-assistant-lora")
model.eval()

print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading vector store...")
client = chromadb.PersistentClient(path="../models/chromadb")
collection = client.get_collection("sre_runbooks")
print(f"Loaded {collection.count()} chunks")
print("All models ready!")


def retrieve_context(question: str, top_k: int = 3) -> list:
    query_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results["documents"][0]


def generate(question: str, context: str | None, max_tokens: int) -> str:
    if context:
        prompt = f"""You are an expert SRE/DevOps assistant. Use the following context from runbooks to answer the question accurately and concisely.

### Context:
{context}

### Question:
{question}

### Answer:"""
    else:
        prompt = f"""### Instruction:
{question}

### Response:"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def ask(question: str, use_rag: bool, use_lora: bool, max_tokens: int):
    if not question.strip():
        return "", ""

    # RAG retrieval
    rag_text = ""
    context = None
    if use_rag:
        chunks = retrieve_context(question)
        context = "\n\n".join(chunks)
        rag_text = "\n\n---\n\n".join([f"**Chunk {i+1}:**\n{c}" for i, c in enumerate(chunks)])

    # Generate
    answer = generate(question, context, int(max_tokens))

    # Mode label
    parts = []
    if use_lora:
        parts.append("LoRA")
    if use_rag:
        parts.append("RAG")
    mode = " + ".join(parts) if parts else "Base model"

    header = f"**Mode: {mode}**\n\n"
    return header + answer, rag_text if rag_text else "RAG disabled — no context retrieved."


# --- Gradio UI ---
with gr.Blocks(title="SRE Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # SRE Knowledge Assistant
    ### LoRA fine-tuned + RAG powered — running on Qwen2.5-3B with T4 GPU
    Ask any DevOps/SRE question. Toggle LoRA and RAG to compare outputs.
    """)

    with gr.Row():
        with gr.Column(scale=2):
            question = gr.Textbox(
                label="Your Question",
                placeholder="e.g. A pod keeps crashing with OOMKilled, what do I do?",
                lines=3,
            )
            with gr.Row():
                use_rag = gr.Checkbox(label="Use RAG (search runbooks)", value=True)
                use_lora = gr.Checkbox(label="Use LoRA (fine-tuned)", value=True)
                max_tokens = gr.Slider(128, 1024, value=512, step=64, label="Max tokens")
            submit = gr.Button("Ask", variant="primary")

        with gr.Column(scale=1):
            gr.Markdown("### How it works")
            gr.Markdown("""
            - **LoRA**: Model fine-tuned on SRE knowledge (0.96% of params)
            - **RAG**: Retrieves relevant runbook sections via vector search
            - **Both**: Best results — grounded answers in SRE style
            - **Neither**: Raw base model output for comparison
            """)

    with gr.Row():
        with gr.Column(scale=2):
            answer = gr.Markdown(label="Answer")
        with gr.Column(scale=1):
            context_display = gr.Markdown(label="Retrieved Context (RAG)")

    gr.Markdown("### Try these examples:")
    gr.Examples(
        examples=[
            ["A pod keeps crashing with OOMKilled, what do I do?"],
            ["Our database connections are maxed out, help!"],
            ["How do I set up monitoring for a production service?"],
            ["SSL certificate is about to expire, what's the process?"],
            ["Disk usage is at 92%, what should I clean up?"],
            ["How do I write a good incident postmortem?"],
        ],
        inputs=question,
    )

    submit.click(fn=ask, inputs=[question, use_rag, use_lora, max_tokens], outputs=[answer, context_display])
    question.submit(fn=ask, inputs=[question, use_rag, use_lora, max_tokens], outputs=[answer, context_display])

demo.launch(server_name="0.0.0.0", server_port=7860)
