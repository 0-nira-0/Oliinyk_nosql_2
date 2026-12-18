# scripts/02_embed.py
import os
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, models

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
RAW_FILE = os.path.join(OUTPUT_DIR, "embeddings_raw.npy")  # для експерименту з метриками в 04
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_specter2() -> SentenceTransformer:
    """
    У репозиторії specter2_base немає конфігурації sentence-transformers,
    тому SentenceTransformer(MODEL_NAME) сам створив би mean pooling.
    Картка моделі бере ембеддинг першого токена ([CLS]), тому збираю модель явно.
    """
    word = models.Transformer(MODEL_NAME, max_seq_length=512)
    pooling = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="cls")
    return SentenceTransformer(modules=[word, pooling], device=get_device())


# 1. Завантажуємо датасет
df = pd.read_parquet(INPUT_PARQUET)

# 2. Формат входу моделі: title [SEP] abstract
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

# 3. Модель
model = load_specter2()
print(f"Модель: {MODEL_NAME}, пристрій: {model.device}, pooling: {model[1].get_pooling_mode_str()}, "
      f"max_seq_length: {model.max_seq_length}")

# Перевірка: що зробив би SentenceTransformer(MODEL_NAME) за замовчуванням
default_model = SentenceTransformer(MODEL_NAME, device=get_device())
print(f"Pooling за замовчуванням у sentence-transformers: {default_model[1].get_pooling_mode_str()}")
sample = texts[:3]
cls_vecs = model.encode(sample, normalize_embeddings=True)
mean_vecs = default_model.encode(sample, normalize_embeddings=True)
print("Cosine між CLS- і mean-ембеддингом тих самих текстів: "
      + ", ".join(f"{c:.4f}" for c in (cls_vecs * mean_vecs).sum(axis=1)))
del default_model

# 4. Кодуємо батчами з нормалізацією до одиничної довжини
embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
).astype(np.float32)

# 5. Перевірки
norms = np.linalg.norm(embeddings, axis=1)
print(f"Оброблено текстів: {len(texts)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {norms[0]:.6f}")
print(f"Мінімальна / максимальна норма: {norms.min():.6f} / {norms.max():.6f}")

# 6–7. Зберігаємо
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(OUTPUT_FILE, embeddings)
print(f"Збережено в {OUTPUT_FILE}, shape={embeddings.shape}, dtype={embeddings.dtype}")

# Додатково: ті самі ембеддинги без нормалізації — лише для питання
# "що було б без нормалізації" у 04_search.py
raw = model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=True,
                   normalize_embeddings=False, convert_to_numpy=True).astype(np.float32)
raw_norms = np.linalg.norm(raw, axis=1)
print(f"Ненормалізовані ембеддинги: норма min/середня/max = {raw_norms.min():.2f}/{raw_norms.mean():.2f}/{raw_norms.max():.2f}")
print(f"Перевірка: max |raw/||raw|| - normalized| = {np.abs(raw / raw_norms[:, None] - embeddings).max():.2e}")
np.save(RAW_FILE, raw)
print(f"Збережено в {RAW_FILE}")
