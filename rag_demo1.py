from sentence_transformers import SentenceTransformer
import numpy as np
import openai
import os
from dotenv import load_dotenv

load_dotenv()

# Your mini knowledge base (replace with your own content)
chunks = [
    "DBMS stands for Database Management System. It stores and manages data.",
    "SQL is a language used to query relational databases like MySQL and PostgreSQL.",
    "NoSQL databases like MongoDB store data as documents instead of tables.",
    "Indexing in databases improves query speed by creating pointers to rows.",
]

model = SentenceTransformer('all-MiniLM-L6-v2')  # downloads once, ~80MB
chunk_embeddings = model.encode(chunks)           # shape: (4, 384)

def retrieve(question, top_k=2):
    q_embed = model.encode([question])[0]
    # Cosine similarity: dot product of normalised vectors
    sims = np.dot(chunk_embeddings, q_embed) / (
        np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(q_embed)
    )
    top_idx = np.argsort(sims)[::-1][:top_k]
    return [chunks[i] for i in top_idx]

def rag_answer(question):
    context = retrieve(question)
    prompt = f"""Use ONLY the context below to answer the question.
Do not use any outside knowledge.

Context:
{chr(10).join(context)}

Question: {question}
Answer:"""

    # Using Groq's fast inference via OpenAI client
    client = openai.OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ.get("GROQ_API_KEY")
    )
    
    resp = client.chat.completions.create(
        model="llama-3.1-8b-instant", 
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return resp.choices[0].message.content

def direct_answer(question):
    """Answer without context retrieval"""
    prompt = f"Question: {question}\nAnswer:"
    
    client = openai.OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ.get("GROQ_API_KEY")
    )
    
    resp = client.chat.completions.create(
        model="llama-3.1-8b-instant", 
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return resp.choices[0].message.content

# Test it
q = "What is the difference between SQL and NoSQL?"
print("RAG Answer (with context):", rag_answer(q))
print("\nDirect Answer (without context):", direct_answer(q))