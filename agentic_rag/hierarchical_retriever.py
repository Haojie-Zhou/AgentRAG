# -*- coding: utf-8 -*-
"""
@desc: 分层检索模块

实现了先检索摘要，再从相关文档中检索具体区块的两步检索策略。
"""

import chromadb
from langchain_core.documents import Document
import os
import pickle
import math
import numpy as np
from rank_bm25 import BM25Okapi
import jieba

from agentic_rag.chains import get_embedding_function
import config

# --- 配置 ---
PERSIST_PATH = "chroma_db"
SUMMARY_COLLECTION_NAME = "doc_summaries"
CHUNK_COLLECTION_NAME = "doc_chunks"

# --- 初始化ChromaDB客户端 ---
# 建议在应用启动时初始化一次，避免重复加载
client = chromadb.PersistentClient(path=PERSIST_PATH)
embedding_function = get_embedding_function()
summary_collection = client.get_collection(SUMMARY_COLLECTION_NAME, embedding_function=embedding_function)
chunk_collection = client.get_collection(CHUNK_COLLECTION_NAME, embedding_function=embedding_function)

# 尝试加载 BM25 索引数据（在 ingest.py 中生成）
_bm25_index = None
_bm25_index_path = os.path.join(PERSIST_PATH, "bm25_index.pkl")
if os.path.exists(_bm25_index_path):
    try:
        with open(_bm25_index_path, "rb") as f:
            _bm25_index = pickle.load(f)
            # 构建 BM25 对象
            tokenized = _bm25_index.get("tokenized_texts", [])
            if tokenized:
                _bm25_obj = BM25Okapi(tokenized)
            else:
                _bm25_obj = None
    except Exception:
        _bm25_index = None
        _bm25_obj = None
else:
    _bm25_obj = None


def hierarchical_retriever(query: str, n_docs=3, n_chunks=5) -> list[Document]:
    """
    执行分层检索。
    1. 在摘要集合中检索，找到最相关的文档。
    2. 在区块集合中，仅从这些相关文档里检索出具体的文本块。
    """
    print("--- 执行分层检索 ---")
    
    # 步骤1: 在摘要层检索，找到最相关的n_docs个文档
    print("--- 步骤1: 检索摘要层 ---")
    summary_results = summary_collection.query(
        query_texts=[query],
        n_results=n_docs,
    )
    
    if not summary_results or not summary_results.get('metadatas') or not summary_results['metadatas'][0]:
        print("未在摘要层找到相关文档。")
        return []

    relevant_doc_sources = [meta['source'] for meta in summary_results['metadatas'][0]]
    if not relevant_doc_sources:
        print("未在摘要层找到相关文档源。")
        return []
    
    print(f"找到相关文档源: {relevant_doc_sources}")

    # 步骤2: 在区块层中，使用元数据过滤器，仅在相关文档中检索
    print("--- 步骤2: 在区块层进行过滤检索 ---")
    
    where_filter = {
        "source": {
            "$in": relevant_doc_sources
        }
    }
    
    chunk_results = chunk_collection.query(
        query_texts=[query],
        n_results=n_chunks,
        where=where_filter
    )

    if not chunk_results or not chunk_results.get('documents') or not chunk_results['documents'][0]:
        print("在相关文档的区块中未找到匹配项。")
        return []

    # 将检索结果格式化为LangChain的Document对象
    final_chunks = []
    for i, doc_text in enumerate(chunk_results['documents'][0]):
        final_chunks.append(
            Document(page_content=doc_text, metadata=chunk_results['metadatas'][0][i])
        )
        
    return final_chunks

def direct_chunk_retriever(query: str, n_chunks=5) -> list[Document]:
    """
    直接在区块集合中进行检索，用于表格型数据或需要高召回率的场景。
    """
    print("--- 执行直接区块检索 ---")

    # 如果未启用混合检索，保持原有行为
    if not getattr(config, "USE_HYBRID_RETRIEVAL", False) or _bm25_obj is None:
        chunk_results = chunk_collection.query(
            query_texts=[query],
            n_results=n_chunks,
        )

        if not chunk_results or not chunk_results.get('documents') or not chunk_results['documents'][0]:
            print("在区块中未找到匹配项。")
            return []

        final_chunks = []
        for i, doc_text in enumerate(chunk_results['documents'][0]):
            final_chunks.append(
                Document(page_content=doc_text, metadata=chunk_results['metadatas'][0][i])
            )
        return final_chunks

    # --- 混合检索路径（BM25 与 Dense 同时检索并融合） ---
    alpha = getattr(config, "HYBRID_BM25_ALPHA", 0.5)
    bm25_top_m = getattr(config, "HYBRID_BM25_TOP_M", 100)
    dense_top_m = getattr(config, "HYBRID_DENSE_TOP_M", 100)
    final_k = getattr(config, "HYBRID_FINAL_TOP_K", n_chunks)

    # 1) BM25 得分（在原始 chunk 文本上）
    try:
        q_tokens = list(jieba.lcut(query))
        bm25_scores = _bm25_obj.get_scores(q_tokens)
        all_chunk_ids = _bm25_index.get("chunk_ids", [])
        all_texts = _bm25_index.get("texts", [])
    except Exception as e:
        print(f"BM25 scoring failed: {e}")
        bm25_scores = []
        all_chunk_ids = []
        all_texts = []

    bm25_candidates = {}
    if bm25_scores and len(bm25_scores) == len(all_chunk_ids):
        top_idxs = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:bm25_top_m]
        for i in top_idxs:
            cid = str(all_chunk_ids[i])
            bm25_candidates[cid] = {"bm25_score": float(bm25_scores[i]), "text": all_texts[i]}

    # 2) Embedding 检索（在摘要集合上检索，得到每个摘要/文档源的语义分）
    source_sem_scores = {}
    try:
        summary_results = summary_collection.query(query_texts=[query], n_results=dense_top_m)
        if summary_results and summary_results.get('ids') and summary_results['ids'][0]:
            for sid, dist, meta in zip(summary_results['ids'][0], summary_results['distances'][0], summary_results['metadatas'][0]):
                source = meta.get('source') if isinstance(meta, dict) else None
                sem = 1.0 / (1.0 + dist)
                if source:
                    # take max sem per source
                    prev = source_sem_scores.get(source, 0.0)
                    source_sem_scores[source] = max(prev, sem)
    except Exception as e:
        print(f"摘要层检索失败: {e}")
        source_sem_scores = {}

    # 3) 从摘要定位到 chunk：获取与 top sources 相关的 chunk（用于为这些 chunk 提供 semantic score）
    source_chunks = {}
    top_sources = list(source_sem_scores.keys())[:bm25_top_m]
    if top_sources:
        try:
            where_filter = {"source": {"$in": top_sources}}
            # 获取这些源中的若干 chunks（不按语义，仅用于候选集合）
            related = chunk_collection.query(query_texts=[query], n_results=bm25_top_m, where=where_filter)
            if related and related.get('ids') and related['ids'][0]:
                for cid, meta in zip(related['ids'][0], related['metadatas'][0]):
                    src = meta.get('source') if isinstance(meta, dict) else None
                    if src:
                        source_chunks[str(cid)] = src
        except Exception:
            source_chunks = {}

    # 4) 合并候选（BM25 candidates 与 summaries 定位到的 chunks）
    candidates = {}
    for cid, info in bm25_candidates.items():
        candidates[cid] = {"bm25_score": info.get('bm25_score', 0.0), "source": None}
    for cid, src in source_chunks.items():
        if cid not in candidates:
            candidates[cid] = {"bm25_score": 0.0, "source": src}
        else:
            candidates[cid]["source"] = src

    if not candidates:
        print("未检索到候选条目")
        return []

    # 5) 计算每个候选的 semantic score（基于其 source 的 summary semantic score）
    sem_scores = {}
    for cid, info in candidates.items():
        src = info.get('source')
        sem_scores[cid] = source_sem_scores.get(src, 0.0)

    # 6) 归一化并融合 BM25 与 semantic scores（按 rate 直接权重相加，不再使用 importance/recency）
    bm_vals = [candidates[cid].get('bm25_score', 0.0) for cid in candidates.keys()]
    sem_vals = [sem_scores.get(cid, 0.0) for cid in candidates.keys()]
    def normalize(vals):
        if not vals:
            return [0.0]*len(vals)
        mn, mx = min(vals), max(vals)
        if mx - mn <= 1e-9:
            return [1.0 if mx>0 else 0.0 for _ in vals]
        return [(v-mn)/(mx-mn) for v in vals]

    norm_bm = normalize(bm_vals)
    norm_sem = normalize(sem_vals)

    final_scores = []
    for i, cid in enumerate(list(candidates.keys())):
        bm = norm_bm[i]
        ss = norm_sem[i]
        # 直接按 rate 加权相加
        final_score = alpha * bm + (1 - alpha) * ss
        final_scores.append((cid, final_score))

    final_scores.sort(key=lambda x: x[1], reverse=True)
    selected = [cid for cid, _ in final_scores[:final_k]]

    # 7) 返回 Document 列表
    docs = []
    try:
        stored = chunk_collection.get(ids=selected)
        for i, sid in enumerate(stored.get('ids', [])):
            docs.append(Document(page_content=stored['documents'][i], metadata=stored['metadatas'][i]))
    except Exception:
        for cid in selected:
            docs.append(Document(page_content='', metadata={}))

    return docs
