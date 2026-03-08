#!/usr/bin/env python3
import os, sys, time, argparse, json, math
from pathlib import Path
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import numpy as np
import openai

from vector_store import FaissIndex
from reranker import ReRanker

# Simple chunker
def chunk_text(text: str, chunk_size_tokens=250, overlap=50):
    # crude token approximation: split by words
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size_tokens]
        chunks.append(' '.join(chunk))
        i += chunk_size_tokens - overlap
    return chunks

def load_documents(data_dir='data'):
    docs = []
    for p in Path(data_dir).glob('*.txt'):
        docs.append({'id': p.name, 'text': p.read_text(encoding='utf-8')})
    return docs

def embed_texts_openai(texts: List[str], model='text-embedding-3-small'):
    # requires OPENAI_API_KEY env var
    openai.api_key = os.getenv('OPENAI_API_KEY')
    resp = openai.Embeddings.create(input=texts, model=model)
    embs = [r['embedding'] for r in resp['data']]
    return embs

def embed_texts_local(texts: List[str], model_name='all-MiniLM-L6-v2'):
    model = SentenceTransformer(model_name)
    embs = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return [e.tolist() for e in embs]

def build_index(chunks: List[dict], embeddings: List[List[float]]):
    dim = len(embeddings[0])
    idx = FaissIndex(dim)
    metas = [{'source': c['source'], 'chunk_id': c['chunk_id'], 'text': c['text']} for c in chunks]
    idx.add(embeddings, metas)
    return idx

def assemble_prompt(query: str, hits: List[dict], max_context_chunks=5):
    # take top-k hits and assemble into simple prompt
    ctx = ''
    for i, h in enumerate(hits[:max_context_chunks]):
        ctx += f"[chunk:{h['meta']['chunk_id']} | {h['meta']['source']} ]\n{h['text']}\n\n"
    prompt = f"You are a precise assistant. Use ONLY the context below to answer the question.\nQuestion: {query}\n\nContext:\n{ctx}\nAnswer concisely and cite chunk ids."
    return prompt

def call_llm_openai(prompt: str, model='gpt-4o-mini'):
    openai.api_key = os.getenv('OPENAI_API_KEY')
    t0 = time.time()
    resp = openai.ChatCompletion.create(model=model, messages=[{'role':'user','content':prompt}])
    t1 = time.time()
    text = resp['choices'][0]['message']['content']
    usage = resp.get('usage', {})
    return text, usage, (t1 - t0)

def simple_local_generation(prompt: str):
    # Placeholder: you should plug a local LLM or OpenAI key
    return "[LOCAL-LLM-PLACEHOLDER] Set OPENAI_API_KEY or integrate a local LLM.", {}, 0.0

def evaluate(mode='local'):
    docs = load_documents('data')
    # chunk docs
    chunks = []
    for d in docs:
        pieces = chunk_text(d['text'], chunk_size_tokens=200, overlap=40)
        for i, p in enumerate(pieces):
            chunks.append({'source': d['id'], 'chunk_id': f"{d['id']}#c{i}", 'text': p})

    # embed
    if mode == 'openai':
        texts = [c['text'] for c in chunks]
        embeddings = embed_texts_openai(texts)
    else:
        texts = [c['text'] for c in chunks]
        embeddings = embed_texts_local(texts)

    # build index
    idx = build_index(chunks, embeddings)

    # reranker
    reranker = ReRanker()

    # sample queries (you can expand these)
    queries = [
        "What are the deliverable objectives and acceptance criteria for Session 3?",
        "How should re-ranking and truncation be implemented in production RAG?"
    ]

    results = []
    for q in queries:
        print('\n=== Query ===', q)
        # embed query
        if mode == 'openai':
            qemb = embed_texts_openai([q])[0]
        else:
            qemb = embed_texts_local([q])[0]

        t0 = time.time()
        raw_hits = idx.search(qemb, top_k=10)
        retrieval_latency = time.time() - t0
        print(f"retrieval hits: {len(raw_hits)} (latency: {retrieval_latency:.3f}s)")

        candidates = []
        for idx_id, dist, meta in raw_hits:
            candidates.append({'text': meta['text'], 'meta': meta})

        # rerank
        ranked, rerank_latency = reranker.rerank(q, candidates)
        print(f"rerank latency: {rerank_latency:.3f}s; top1 score: {ranked[0]['score']:.3f}")

        # assemble prompt with top5
        prompt = assemble_prompt(q, ranked, max_context_chunks=5)

        # LLM-only baseline (if using OpenAI)
        if mode == 'openai':
            baseline_prompt = q  # naive LLM-only: just the question
            bl_text, bl_usage, bl_lat = call_llm_openai(baseline_prompt)
        else:
            bl_text, bl_usage, bl_lat = simple_local_generation(q)

        # RAG answer
        if mode == 'openai':
            rag_text, rag_usage, rag_lat = call_llm_openai(prompt)
        else:
            rag_text, rag_usage, rag_lat = simple_local_generation(prompt)

        # simple provenance coverage: count how many words in answer overlap with top chunks
        top_texts = ' '.join([r['text'] for r in ranked[:5]]).lower()
        ans_words = rag_text.lower().split()
        overlap = sum(1 for w in ans_words if w in top_texts)
        provenance_coverage = overlap / max(1, len(ans_words))

        out = {
            'query': q,
            'retrieval_latency_s': retrieval_latency,
            'rerank_latency_s': rerank_latency,
            'llm_baseline_latency_s': bl_lat,
            'llm_rag_latency_s': rag_lat,
            'provenance_coverage': provenance_coverage,
            'baseline_answer': bl_text,
            'rag_answer': rag_text
        }
        results.append(out)
        print('Baseline answer (truncated):', bl_text[:400])
        print('RAG answer (truncated):', rag_text[:400])
        print('Provenance coverage:', provenance_coverage)

    # save results
    Path('outputs').mkdir(exist_ok=True)
    with open('outputs/results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print('\nSaved outputs/results.json')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['local','openai'], default='local')
    args = parser.parse_args()
    evaluate(mode=args.mode)
