# scripts/04_search.py
import os
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer, models

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5
# Необов'язкова змінна для локального емулятора Pinecone Local (див. README)
PINECONE_HOST = os.getenv("PINECONE_HOST")

SEMANTIC_QUERY = "teaching machines to recognize objects in pictures"
FILTER_QUERY = "reinforcement learning agents that learn a policy from rewards"
RECENT_FROM = 2022  # останні 5 років у знімку arXiv: 2022–2026
OLD_BEFORE = 2015
METRIC_QUERY = "detecting fake news on social media"


def load_specter2() -> SentenceTransformer:
    # CLS pooling, як у картці моделі (пояснення в 02_embed.py і README)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    word = models.Transformer(MODEL_NAME, max_seq_length=512)
    pooling = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="cls")
    return SentenceTransformer(modules=[word, pooling], device=device)


pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"], **({"host": PINECONE_HOST} if PINECONE_HOST else {}))
index = pc.Index(host="http://" + pc.describe_index(INDEX_NAME).host) if PINECONE_HOST else pc.Index(INDEX_NAME)
model = load_specter2()
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract
by_arxiv_id = df.set_index("id")
embeddings = np.load("embeddings/embeddings.npy")


def encode_query(text: str) -> np.ndarray:
    """Запит кодуємо тією ж моделлю і так само нормалізуємо."""
    return model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)


def search(query: str, top_k: int = TOP_K, metadata_filter: dict | None = None):
    params = {"vector": encode_query(query).tolist(), "top_k": top_k, "include_metadata": True}
    if metadata_filter:
        params["filter"] = metadata_filter
    return index.query(**params).matches


def print_matches(matches) -> None:
    if not matches:
        print("  (порожня видача)")
    for rank, m in enumerate(matches, 1):
        meta = m.metadata
        full_abstract = by_arxiv_id.loc[meta["arxiv_id"], "abstract"]
        print(f"  {rank}. [{m.score:.4f}] {meta['title']}")
        print(f"     {meta['category']} | {int(meta['year'])} | arXiv:{meta['arxiv_id']}")
        print(f"     {full_abstract[:180]}...")


def local_mask(metadata_filter: dict | None) -> np.ndarray:
    """Той самий фільтр, перекладений на pandas, для незалежної перевірки."""
    mask = np.ones(len(df), dtype=bool)
    for field, cond in (metadata_filter or {}).items():
        for op, value in cond.items():
            col = df[field]
            if op == "$eq":
                mask &= (col == value).to_numpy()
            elif op == "$gte":
                mask &= (col >= value).to_numpy()
            elif op == "$lt":
                mask &= (col < value).to_numpy()
            elif op == "$in":
                mask &= col.isin(value).to_numpy()
    return mask


def check_against_exact(query: str, matches, metadata_filter: dict | None = None) -> None:
    """Порівнюємо видачу Pinecone з точним brute-force пошуком у numpy."""
    mask = local_mask(metadata_filter)
    scores = embeddings @ encode_query(query)
    scores[~mask] = -np.inf
    exact = set(df["id"].to_numpy()[np.argsort(-scores)[:TOP_K]])
    got = {m.metadata["arxiv_id"] for m in matches}
    ok_filter = all(mask[df.index[df["id"] == m.metadata["arxiv_id"]][0]] for m in matches)
    print(f"  Статей, що проходять фільтр: {mask.sum()} | всі результати відповідають фільтру: {ok_filter} "
          f"| recall@{TOP_K} відносно точного пошуку: {len(exact & got) / TOP_K:.2f}")
    if "reinforcement" in query:
        rl = df["abstract"].str.contains("reinforcement learning", case=False).to_numpy()
        print(f"  З них анотацій зі словосполученням 'reinforcement learning': {(mask & rl).sum()}")


# ---------------------------------------------------------------- 1. Чистий семантичний пошук
print("=" * 100)
print(f"1. Семантичний пошук без фільтрів: \"{SEMANTIC_QUERY}\"")
res = search(SEMANTIC_QUERY)
print_matches(res)
check_against_exact(SEMANTIC_QUERY, res)
all_scores = embeddings @ encode_query(SEMANTIC_QUERY)
print(f"  Розподіл cosine запиту з усіма 10 000 статей: min={all_scores.min():.4f}, медіана={np.median(all_scores):.4f}, "
      f"max={all_scores.max():.4f}")

# ---------------------------------------------------------------- 2. Пошук з фільтрами
filter_a = {"year": {"$gte": RECENT_FROM}, "category": {"$eq": "cs.LG"}}
filter_b = {"year": {"$lt": OLD_BEFORE}}
filter_c = {"year": {"$gte": RECENT_FROM}, "category": {"$in": ["cs.AI", "cs.RO", "cs.MA"]}}

print("=" * 100)
print(f"2.0. Той самий запит без фільтра: \"{FILTER_QUERY}\"")
res0 = search(FILTER_QUERY)
print_matches(res0)
check_against_exact(FILTER_QUERY, res0)

print("-" * 100)
print(f"2.A. Фільтр A {filter_a}")
res_a = search(FILTER_QUERY, metadata_filter=filter_a)
print_matches(res_a)
check_against_exact(FILTER_QUERY, res_a, filter_a)

print("-" * 100)
print(f"2.B. Фільтр B {filter_b}")
res_b = search(FILTER_QUERY, metadata_filter=filter_b)
print_matches(res_b)
check_against_exact(FILTER_QUERY, res_b, filter_b)

print("-" * 100)
print(f"2.C. Фільтр C {filter_c}")
res_c = search(FILTER_QUERY, metadata_filter=filter_c)
print_matches(res_c)
check_against_exact(FILTER_QUERY, res_c, filter_c)

print("-" * 100)
ids = lambda ms: {m.metadata["arxiv_id"] for m in ms}
print("Порівняння видач:")
print(f"  без фільтра ∩ A: {len(ids(res0) & ids(res_a))}, без фільтра ∩ B: {len(ids(res0) & ids(res_b))}, "
      f"A ∩ B: {len(ids(res_a) & ids(res_b))}, A ∩ C: {len(ids(res_a) & ids(res_c))}")
for name, ms in [("без фільтра", res0), ("A", res_a), ("B", res_b), ("C", res_c)]:
    sc = [m.score for m in ms]
    print(f"  {name:12s} score top-1 = {sc[0]:.4f}, top-5 = {sc[-1]:.4f}, середній = {np.mean(sc):.4f}, "
          f"роки: {sorted(int(m.metadata['year']) for m in ms)}")

# ---------------------------------------------------------------- 3. Порівняння метрик локально
print("=" * 100)
print(f"3. Порівняння метрик на локальних ембеддингах: \"{METRIC_QUERY}\"")
q = encode_query(METRIC_QUERY)
norms = np.linalg.norm(embeddings, axis=1)
print(f"  Норми ембеддингів корпусу: min={norms.min():.6f}, max={norms.max():.6f}; норма запиту: {np.linalg.norm(q):.6f}")

cosine = embeddings @ q / (norms * np.linalg.norm(q))
dot = embeddings @ q
l2 = np.linalg.norm(embeddings - q, axis=1)

rankings = {
    "cosine (більше = краще)": np.argsort(-cosine)[:TOP_K],
    "dot product (більше = краще)": np.argsort(-dot)[:TOP_K],
    "L2-distance (менше = краще)": np.argsort(l2)[:TOP_K],
}
for name, top in rankings.items():
    print(f"\n  {name}:")
    for rank, i in enumerate(top, 1):
        print(f"    {rank}. cos={cosine[i]:.4f} dot={dot[i]:.4f} L2={l2[i]:.4f} | {df.loc[i, 'title'][:85]}")

top_sets = [list(t) for t in rankings.values()]
print(f"\n  Однаковий порядок top-{TOP_K} cosine/dot: {top_sets[0] == top_sets[1]}, cosine/L2: {top_sets[0] == top_sets[2]}")
print(f"  Максимальна різниця |cos - dot| по всьому корпусу: {np.abs(cosine - dot).max():.2e}")
print(f"  Перевірка L2^2 = 2 - 2*cos: max |L2^2 - (2 - 2cos)| = {np.abs(l2 ** 2 - (2 - 2 * cosine)).max():.2e}")
full_cos, full_l2 = np.argsort(-cosine), np.argsort(l2)
print(f"  Top-100 за cosine і L2 збігається разом з порядком: {np.array_equal(full_cos[:100], full_l2[:100])}")
diff = np.flatnonzero(full_cos != full_l2)
gap = np.abs(np.diff(cosine[full_cos])).min()
print(f"  Позицій з 10 000, де порядок cosine і L2 відрізняється: {len(diff)} "
      f"(найменша різниця cosine між сусідами: {gap:.1e}, це рівень похибки float32)")

# ---------------------------------------------------------------- 4. Те саме без нормалізації
print("=" * 100)
print(f"4. Ті самі метрики на НЕнормалізованих ембеддингах (embeddings_raw.npy): \"{METRIC_QUERY}\"")
raw = np.load("embeddings/embeddings_raw.npy")
q_raw = model.encode([METRIC_QUERY], normalize_embeddings=False, convert_to_numpy=True)[0].astype(np.float32)
raw_norms = np.linalg.norm(raw, axis=1)
print(f"  Норми корпусу: min={raw_norms.min():.2f}, середня={raw_norms.mean():.2f}, max={raw_norms.max():.2f}; "
      f"норма запиту: {np.linalg.norm(q_raw):.2f}")

cos_raw = raw @ q_raw / (raw_norms * np.linalg.norm(q_raw))
dot_raw = raw @ q_raw
l2_raw = np.linalg.norm(raw - q_raw, axis=1)
raw_rankings = {
    "cosine": np.argsort(-cos_raw)[:TOP_K],
    "dot product": np.argsort(-dot_raw)[:TOP_K],
    "L2-distance": np.argsort(l2_raw)[:TOP_K],
}
base = list(rankings["cosine (більше = краще)"])
for name, top in raw_rankings.items():
    print(f"\n  {name} (спільних з нормалізованим cosine top-{TOP_K}: {len(set(top) & set(base))}):")
    for rank, i in enumerate(top, 1):
        print(f"    {rank}. cos={cos_raw[i]:.4f} dot={dot_raw[i]:.2f} L2={l2_raw[i]:.2f} норма={raw_norms[i]:.2f} | "
              f"{df.loc[i, 'title'][:70]}")
top100 = lambda s, desc=True: set(np.argsort(-s if desc else s)[:100])
print(f"\n  Спільних у top-100 з cosine: dot={len(top100(dot_raw) & top100(cos_raw))}, "
      f"L2={len(top100(l2_raw, desc=False) & top100(cos_raw))}")
