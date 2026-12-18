# scripts/03_load_to_pinecone.py
import os
import json
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 100   # 200 векторів у JSON важать ~3.6 MB, а ліміт запиту upsert — 2 MB (див. README)
METRIC = "cosine"  # ембеддинги нормалізовані, обґрунтування в README
# Необов'язкова змінна для локального емулятора Pinecone Local (див. README);
# без неї скрипт працює з хмарним Pinecone
PINECONE_HOST = os.getenv("PINECONE_HOST")

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"], **({"host": PINECONE_HOST} if PINECONE_HOST else {}))


def open_index(name: str):
    if PINECONE_HOST:
        return pc.Index(host="http://" + pc.describe_index(name).host)
    return pc.Index(name)


# Створюємо індекс (якщо не існує)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric=METRIC,
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),  # Starter: лише aws/us-east-1
    )
    print(f"Створено індекс {INDEX_NAME} (dimension={VECTOR_DIM}, metric={METRIC})")
else:
    print(f"Індекс {INDEX_NAME} вже існує")

while not pc.describe_index(INDEX_NAME).status["ready"]:
    time.sleep(2)

desc = pc.describe_index(INDEX_NAME)
print(f"Параметри індексу: dimension={desc.dimension}, metric={desc.metric}")
index = open_index(INDEX_NAME)

# Завантажуємо дані
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
assert len(df) == len(embeddings), "кількість рядків і ембеддингів не збігається"
assert embeddings.shape[1] == VECTOR_DIM

# Формуємо вектори з метаданими і завантажуємо батчами
batch_bytes, meta_bytes = [], []
for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Upsert у Pinecone"):
    batch = df.iloc[start:start + BATCH_SIZE]
    vectors = []
    for i, row in batch.iterrows():
        vectors.append({
            "id": f"paper_{i}",
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": row["id"],
                "title": row["title"],
                "abstract": row["abstract"][:500],
                "authors": row["authors"][:200],
                "year": int(row["year"]),
                "category": row["category"],
            },
        })
    batch_bytes.append(len(json.dumps({"vectors": vectors})))
    meta_bytes.extend(len(json.dumps(v["metadata"])) for v in vectors)
    index.upsert(vectors=vectors)

# Serverless-індекс оновлює статистику з невеликою затримкою
expected = len(df)
for _ in range(30):
    total = index.describe_index_stats().total_vector_count
    if total >= expected:
        break
    time.sleep(2)

print(f"Розмір метаданих одного вектора (JSON): середній {np.mean(meta_bytes):.0f} B, максимальний {max(meta_bytes)} B")
print(f"Розмір JSON-тіла одного upsert-запиту: до {max(batch_bytes) / 1e6:.2f} MB (ліміт 2 MB)")
print(f"Векторів в індексі: {total}")
