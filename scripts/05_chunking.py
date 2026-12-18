# scripts/05_chunking.py
import os
import re
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer, models

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
N_PAPERS = 30
CHUNK_WORDS = 60        # розмір fixed-size чанка у словах
OVERLAP_WORDS = 10      # перекриття ~17% (у лекції рекомендовано 10–20%)
SEMANTIC_MAX_WORDS = 60 # ліміт слів для semantic-чанка
OVERLAP_STUDY = [0, 10, 20, 30]
BATCH_SIZE = 100
TOP_K = 5
INDEXES = {"fixed": "arxiv-chunks-fixed", "semantic": "arxiv-chunks-semantic"}
# Необов'язкова змінна для локального емулятора Pinecone Local (див. README)
PINECONE_HOST = os.getenv("PINECONE_HOST")

TEST_QUERIES = [
    ("simulating how crowds evacuate a city after an earthquake", "earthquake evacuation"),
    ("how fast a rumour reaches every node with push and pull communication", "rumour spreading"),
    ("mobile app that helps monitor pregnant women", "Pregnant Women"),
    ("LLM judge scores change depending on other items evaluated in the same prompt", "Judged in Company"),
    ("detecting hidden malicious Android apps using social network analysis", "HomDroid"),
]


def load_specter2() -> SentenceTransformer:
    # CLS pooling, як у картці моделі (пояснення в 02_embed.py і README)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    word = models.Transformer(MODEL_NAME, max_seq_length=512)
    pooling = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="cls")
    return SentenceTransformer(modules=[word, pooling], device=device)


pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"], **({"host": PINECONE_HOST} if PINECONE_HOST else {}))
model = load_specter2()
df = pd.read_parquet("data/arxiv_subset.parquet")

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text) if s.strip()]


def fixed_size_chunks(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Вікно з size слів, крок size - overlap."""
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def semantic_chunks(text: str, max_words: int = SEMANTIC_MAX_WORDS) -> list[str]:
    """Додаємо речення до чанка, поки не перевищимо max_words; речення не ріжемо."""
    chunks, current, current_len = [], [], 0
    for sentence in split_sentences(text):
        n = len(sentence.split())
        if current and current_len + n > max_words:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def ends_mid_sentence(chunk: str) -> bool:
    return not chunk.rstrip().endswith((".", "!", "?"))


# ---------------------------------------------------------------- 1. 30 найдовших анотацій
df["n_words"] = df["abstract"].str.split().str.len()
papers = df.sort_values("n_words", ascending=False).head(N_PAPERS).reset_index(drop=True)
n_tokens = [len(ids) for ids in model.tokenizer((papers["title"] + " [SEP] " + papers["abstract"]).tolist(), verbose=False)["input_ids"]]
print(f"Обрано {len(papers)} статей: від {papers['n_words'].min()} до {papers['n_words'].max()} слів в анотації")
print(f"Токенів у 'title [SEP] abstract': від {min(n_tokens)} до {max(n_tokens)}; більше 512: {sum(t > 512 for t in n_tokens)}")

# ---------------------------------------------------------------- 2. Дві стратегії
records = {"fixed": [], "semantic": []}
for _, p in papers.iterrows():
    for name, chunks in (("fixed", fixed_size_chunks(p["abstract"])), ("semantic", semantic_chunks(p["abstract"]))):
        for n, chunk in enumerate(chunks):
            records[name].append({
                "id": f"{name}_{p['id'].replace('/', '_')}_{n}",
                "text": chunk,
                "metadata": {
                    "arxiv_id": p["id"],
                    "title": p["title"],
                    "text": chunk,
                    "chunk_index": n,
                    "year": int(p["year"]),
                    "category": p["category"],
                },
            })

print("\nСтатистика чанків:")
for name, recs in records.items():
    lens = [len(r["text"].split()) for r in recs]
    cut = sum(ends_mid_sentence(r["text"]) for r in recs)
    print(f"  {name:9s}: {len(recs)} чанків, слів у чанку min/середнє/max = {min(lens)}/{np.mean(lens):.1f}/{max(lens)}, "
          f"чанків, що закінчуються посеред речення: {cut}")

print(f"\nВплив overlap на fixed-size (вікно {CHUNK_WORDS} слів):")
total_words = int(papers["n_words"].sum())
for ov in OVERLAP_STUDY:
    chunks = [c for a in papers["abstract"] for c in fixed_size_chunks(a, CHUNK_WORDS, ov)]
    chunk_words = sum(len(c.split()) for c in chunks)
    cut = sum(ends_mid_sentence(c) for c in chunks)
    print(f"  overlap={ov:2d}: {len(chunks):3d} чанків, слів у чанках {chunk_words} при {total_words} в оригіналі "
          f"(дублювання x{chunk_words / total_words:.2f}), обрізаних на кінці чанків: {cut}")

example = papers.iloc[0]
print(f"\nПриклад розбиття: \"{example['title']}\"")
for name, fn in (("fixed", fixed_size_chunks), ("semantic", semantic_chunks)):
    for n, c in enumerate(fn(example["abstract"])[:3]):
        print(f"  {name} #{n} ({len(c.split())} слів): {c[:110]} ... {c[-50:]}")

# ---------------------------------------------------------------- 3–5. Індекси, ембеддинги, завантаження
def recreate_index(name: str):
    if name in pc.list_indexes().names():
        pc.delete_index(name)
        while name in pc.list_indexes().names():
            time.sleep(1)
    pc.create_index(name=name, dimension=VECTOR_DIM, metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    while not pc.describe_index(name).status["ready"]:
        time.sleep(2)
    return pc.Index(host="http://" + pc.describe_index(name).host) if PINECONE_HOST else pc.Index(name)


indexes = {}
for name, recs in records.items():
    index = recreate_index(INDEXES[name])
    vectors = model.encode([r["text"] for r in recs], batch_size=64, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
    for start in tqdm(range(0, len(recs), BATCH_SIZE), desc=f"Upsert {INDEXES[name]}"):
        batch = recs[start:start + BATCH_SIZE]
        index.upsert(vectors=[{"id": r["id"], "values": v.tolist(), "metadata": r["metadata"]}
                              for r, v in zip(batch, vectors[start:start + BATCH_SIZE])])
    for _ in range(30):
        total = index.describe_index_stats().total_vector_count
        if total >= len(recs):
            break
        time.sleep(2)
    print(f"  {INDEXES[name]}: векторів в індексі {total}")
    indexes[name] = index


# ---------------------------------------------------------------- 6. Пошук по чанках
def search_chunks(index, query: str, top_k: int = TOP_K):
    q = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    return index.query(vector=q.tolist(), top_k=top_k, include_metadata=True).matches


summary = []
for query, target in TEST_QUERIES:
    print("\n" + "=" * 100)
    print(f"Запит: \"{query}\" (очікувана стаття містить у назві \"{target}\")")
    row = {"query": query}
    for name, index in indexes.items():
        matches = search_chunks(index, query)
        print(f"  --- {name} ---")
        for rank, m in enumerate(matches, 1):
            meta = m.metadata
            print(f"  {rank}. [{m.score:.4f}] {meta['title'][:70]} | чанк #{int(meta['chunk_index'])}")
            print(f"     {meta['text'][:160]}...")
        ranks = [r for r, m in enumerate(matches, 1) if target.lower() in m.metadata["title"].lower()]
        row[name] = (f"позиція {ranks[0] if ranks else '—'}, статей {len({m.metadata['arxiv_id'] for m in matches})}, "
                     f"top-1 {matches[0].score:.4f}, top-1 чанк починається з середини речення: "
                     f"{not matches[0].metadata['text'][:1].isupper()}")
    summary.append(row)

print("\n" + "=" * 100)
print("Підсумок: позиція першого чанка цільової статті, різних статей у top-5, score top-1")
for row in summary:
    print(f"  \"{row['query']}\"")
    print(f"     fixed:    {row['fixed']}")
    print(f"     semantic: {row['semantic']}")
