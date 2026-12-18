# scripts/01_prepare_data.py
import json
import os
import random
import pandas as pd
from tqdm import tqdm

INPUT_FILE  = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000
# Відхилення від умови: перші 10 000 рядків файлу — це статті 2007 року (id 0704.xxxx),
# тому замість них беру відтворювану випадкову вибірку (reservoir sampling, seed=42)
# з усього файлу серед статей з основною категорією cs.*
SEED = 42
CATEGORY_PREFIX = "cs."

os.makedirs("data", exist_ok=True)

def clean_text(text: str) -> str:
    """Прибираємо переноси рядків і подвійні пробіли, які є в title/abstract arXiv."""
    return " ".join(text.split())

def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті — це дата публікації на arXiv.
    update_date — дата останнього оновлення, вона може бути на роки пізніше.
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            # Рік стоїть на 4-й позиції після split по пробілу
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Запасний варіант: update_date у форматі "YYYY-MM-DD"
    return int(paper.get("update_date", "2000-01-01")[:4])

def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо у читабельний рядок "Прізвище І., Прізвище І."
    Якщо authors_parsed відсутній — беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # не більше 10 авторів
            last  = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        return ", ".join(parts)
    # Запасний варіант: сирий рядок авторів
    return clean_text(paper.get("authors", ""))

rng = random.Random(SEED)
records = []
total_lines = 0
candidates = 0
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Читаємо датасет", mininterval=5):
        line = line.strip()
        if not line:
            continue
        total_lines += 1
        paper = json.loads(line)

        abstract = paper.get("abstract", "").strip()
        title    = paper.get("title", "").strip()

        # Пропускаємо записи без анотації або заголовка
        if not abstract or not title:
            continue

        # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
        # Беремо першу як основну
        categories_raw = paper.get("categories", "unknown")
        primary_category = categories_raw.split()[0]
        if not primary_category.startswith(CATEGORY_PREFIX):
            continue

        record = {
            "id":       paper["id"],
            "title":    clean_text(title),
            "abstract": clean_text(abstract),
            "authors":  format_authors(paper),
            "year":     extract_year(paper),
            "category": primary_category,
        }

        # Reservoir sampling: кожен кандидат має однакову ймовірність потрапити у вибірку
        candidates += 1
        if len(records) < MAX_RECORDS:
            records.append(record)
        else:
            j = rng.randrange(candidates)
            if j < MAX_RECORDS:
                records[j] = record

df = pd.DataFrame(records).sort_values("id").reset_index(drop=True)
print(f"\nРядків у файлі: {total_lines}")
print(f"Кандидатів з основною категорією {CATEGORY_PREFIX}*: {candidates}")
print(f"\nЗавантажено статей: {len(df)}")
print(f"Унікальних id: {df['id'].nunique()}")
print(f"\nРозподіл за категоріями (топ-10):")
print(df["category"].value_counts().head(10))
print(f"\nРозподіл за роками:")
print(df["year"].value_counts().sort_index().to_string())
print(f"\nСтатей до 2015 року: {(df['year'] < 2015).sum()}")
print(f"Статей за 2022–2026 роки: {(df['year'] >= 2022).sum()}")
print(f"cs.LG за 2022–2026 роки: {((df['year'] >= 2022) & (df['category'] == 'cs.LG')).sum()}")
n_words = df["abstract"].str.split().str.len()
print(f"Слів в анотації: медіана {n_words.median():.0f}, мінімум {n_words.min()}, максимум {n_words.max()}")
print(f"\nПриклад запису:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"\nЗбережено в {OUTPUT_FILE}")
