"""
SRE Assistant API
Combines LoRA fine-tuned model + RAG retrieval into a single FastAPI app.
"""
import torch
import chromadb
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from sentence_transformers import SentenceTransformer

app = FastAPI(title="SRE Assistant", description="LoRA + RAG powered SRE knowledge assistant")

model = None
tokenizer = None
embedder = None
collection = None


class Query(BaseModel):
    question: str
    use_rag: bool = True
    use_lora: bool = True
    max_tokens: int = 512


class Response(BaseModel):
    answer: str
    mode: str
    rag_context: list | None = None


@app.on_event("startup")
def load_models():
    global model, tokenizer, embedder, collection

    BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
    LORA_PATH = "../models/sre-assistant-lora"

    print("Loading base model...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model.eval()

    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("Loading vector store...")
    client = chromadb.PersistentClient(path="../models/chromadb")
    collection = client.get_collection("sre_runbooks")
    print(f"Vector store loaded: {collection.count()} chunks")
    print("All models loaded!")


def retrieve_context(question: str, top_k: int = 3) -> list:
    query_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results["documents"][0]


def generate_answer(question: str, context: str | None, max_tokens: int) -> str:
    if context:
        prompt = f"""You are an expert SRE/DevOps assistant. Use the following context from runbooks to answer the question accurately.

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

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.strip()


@app.post("/ask", response_model=Response)
def ask(query: Query):
    rag_chunks = None
    context = None

    if query.use_rag:
        rag_chunks = retrieve_context(query.question)
        context = "\n\n".join(rag_chunks)

    answer = generate_answer(query.question, context, query.max_tokens)

    mode_parts = []
    if query.use_lora:
        mode_parts.append("LoRA")
    if query.use_rag:
        mode_parts.append("RAG")
    mode = " + ".join(mode_parts) if mode_parts else "base"

    return Response(answer=answer, mode=mode, rag_context=rag_chunks)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "vector_store_chunks": collection.count() if collection else 0,
    }
