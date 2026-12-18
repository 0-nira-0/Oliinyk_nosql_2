# scripts/06_hybrid_search.py
import os
import re
import math
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer, models
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати
SHOW = 5
RRF_K = 60
# Необов'язкова змінна для локального емулятора Pinecone Local (див. README)
PINECONE_HOST = os.getenv("PINECONE_HOST")

# Запит -> (назва, проста перевірка релевантності для таблиці порівняння)
QUERIES = {
    "BERT fine-tuning": (
        "згадує модель сімейства BERT",
        lambda r: "BERT" in r["title"] + " " + r["abstract"],
    ),
    "Yann LeCun convolutional networks": (
        "про згорткові мережі (convolutional)",
        lambda r: "convolutional" in (r["title"] + " " + r["abstract"]).lower(),
    ),
    "making computers understand human emotions from text": (
        "про емоції / сентимент / афект",
        lambda r: re.search(r"emotion|sentiment|affective", (r["title"] + " " + r["abstract"]).lower()) is not None,
    ),
}


def load_specter2() -> SentenceTransformer:
    # CLS pooling, як у картці моделі (пояснення в 02_embed.py і README)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    word = models.Transformer(MODEL_NAME, max_seq_length=512)
    pooling = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="cls")
    return SentenceTransformer(modules=[word, pooling], device=device)


pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"], **({"host": PINECONE_HOST} if PINECONE_HOST else {}))
index = pc.Index(host="http://" + pc.describe_index(INDEX_NAME).host) if PINECONE_HOST else pc.Index(INDEX_NAME)
model = load_specter2()
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


# ---------------------------------------------------------------- BM25 за заголовками й анотаціями
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


corpus = (df["title"] + " " + df["abstract"]).tolist()
bm25 = BM25Okapi([tokenize(doc) for doc in corpus])
print(f"BM25-індекс побудовано для {len(corpus)} документів (title + abstract)")
print(f"Статей з автором LeCun у вибірці: {df['authors'].str.contains('LeCun').sum()}")
tokens = [set(tokenize(doc)) for doc in corpus]
print(f"Документів BM25-корпусу з токеном 'yann': {sum('yann' in t for t in tokens)}, з токеном 'lecun': {sum('lecun' in t for t in tokens)}")


def bm25_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    scores = bm25.get_scores(tokenize(query))
    top = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in top]


def vector_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    q = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    matches = index.query(vector=q.tolist(), top_k=top_k, include_metadata=False).matches
    return [(int(m.id.split("_")[1]), float(m.score)) for m in matches]  # id = "paper_<рядок parquet>"


def rrf(ranked_lists: list[list[tuple[int, float]]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = сума 1 / (k + rank), rank починається з 1."""
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (doc, _) in enumerate(ranked, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def hybrid_search(query: str, k: int = RRF_K):
    bm = bm25_search(query)
    vec = vector_search(query)
    return rrf([bm, vec], k=k), bm, vec


def position(doc: int, ranked: list[tuple[int, float]]) -> str:
    for rank, (d, _) in enumerate(ranked, 1):
        if d == doc:
            return f"#{rank}"
    return "—"


def short(doc: int) -> str:
    r = df.loc[doc]
    return f"{r['title'][:75]} ({r['category']}, {r['year']})"


table = []
for query, (relevance_name, is_relevant) in QUERIES.items():
    fused, bm, vec = hybrid_search(query)
    print("\n" + "=" * 100)
    print(f"Запит: \"{query}\"  (релевантність для таблиці: {relevance_name})")

    print("  BM25 top-5:")
    for rank, (doc, s) in enumerate(bm[:SHOW], 1):
        print(f"    {rank}. [{s:.3f}] {short(doc)}")
    print("  Векторний (Pinecone) top-5:")
    for rank, (doc, s) in enumerate(vec[:SHOW], 1):
        print(f"    {rank}. [{s:.4f}] {short(doc)}")
    print(f"  Гібридний RRF (k={RRF_K}) top-5:")
    for rank, (doc, s) in enumerate(fused[:SHOW], 1):
        print(f"    {rank}. [RRF {s:.5f}] BM25 {position(doc, bm)}, вектор {position(doc, vec)} | {short(doc)}")

    top5 = {"BM25": [d for d, _ in bm[:SHOW]], "Вектор": [d for d, _ in vec[:SHOW]], "Гібрид": [d for d, _ in fused[:SHOW]]}
    only_hybrid = [d for d in top5["Гібрид"] if d not in top5["BM25"] and d not in top5["Вектор"]]
    print(f"  У гібридному top-5, але не в top-5 жодного окремого методу: {len(only_hybrid)}")
    for d in only_hybrid:
        print(f"    - BM25 {position(d, bm)}, вектор {position(d, vec)} | {short(d)}")
    print(f"  Спільних документів у top-{TOP_K} BM25 і векторного: {len({d for d, _ in bm} & {d for d, _ in vec})}")

    fused_k1, _, _ = hybrid_search(query, k=1)
    print(f"  RRF k=1 top-5:")
    for rank, (doc, s) in enumerate(fused_k1[:SHOW], 1):
        print(f"    {rank}. [RRF {s:.4f}] BM25 {position(doc, bm)}, вектор {position(doc, vec)} | {short(doc)}")
    same = [d for d, _ in fused_k1[:SHOW]] == top5["Гібрид"]
    common = len({d for d, _ in fused_k1[:SHOW]} & set(top5["Гібрид"]))
    print(f"  k=1 vs k=60: однаковий порядок top-5: {same}, спільних документів: {common}/5")

    row = {"query": query}
    for method, docs in top5.items():
        row[method] = sum(bool(is_relevant(df.loc[d])) for d in docs)
    table.append(row)

print("\n" + "=" * 100)
print("Таблиця: кількість релевантних документів у top-5 (критерій релевантності вказано біля запиту)")
print(f"  {'Запит':55s} | BM25 | Вектор | Гібрид")
for row in table:
    print(f"  {row['query']:55s} | {row['BM25']}/5  | {row['Вектор']}/5    | {row['Гібрид']}/5")
