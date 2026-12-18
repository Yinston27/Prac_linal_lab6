"""LSA для задания 2. Запуск из любой папки: python task2_lsa.py."""
import ast
import csv
import re
from pathlib import Path

import numpy as np
import pymorphy3
from matplotlib import font_manager
from nltk.corpus import stopwords
from wordcloud import WordCloud

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "task2-output"


def preprocess(documents):
    morph = pymorphy3.MorphAnalyzer()
    stop = set(stopwords.words("russian"))
    stop.update({"всё", "каждый", "часто", "являться"})
    # Уточняем неоднозначные формы с учётом смысла предложений.
    corrections = {"графовые": "графовый", "больших": "большой"}
    cleaned = []
    for document in documents:
        terms = []
        for word in re.findall(r"[а-яё]+", document.lower()):
            lemma = corrections.get(word) or morph.parse(word)[0].normal_form
            if word not in stop and lemma not in stop:
                terms.append(lemma)
        cleaned.append(terms)
    return cleaned


def term_matrix(cleaned):
    vocabulary = sorted({word for terms in cleaned for word in terms})
    counts = [[terms.count(word) for terms in cleaned] for word in vocabulary]
    return vocabulary, np.array(counts, dtype=float)


def top_five(vector):
    # При равенстве с точностью до 12 знаков сохраняем порядок строк.
    return np.argsort(-np.round(np.abs(vector), 12), kind="stable")[:5]


def save_cloud(words, u, number):
    # Нижний порог размера делает видимыми даже очень малые веса.
    weights = np.abs(u)
    sizes = 30 + 110 * np.sqrt(weights / weights.max())
    font = font_manager.findfont("DejaVu Sans")
    main_words = {words[i] for i in top_five(u)}
    accent = "#005b72" if number == 1 else "#9b3625"

    def color(word, **kwargs):
        return accent if word in main_words else "#48596a"

    cloud = WordCloud(
        font_path=font, width=2000, height=1030, margin=8,
        max_words=len(words), max_font_size=140, min_font_size=18,
        prefer_horizontal=1, relative_scaling=1, random_state=6,
        background_color="white", color_func=color,
    )
    cloud.generate_from_frequencies(dict(zip(words, sizes)))
    placed = {item[0][0] for item in cloud.layout_}
    if placed != set(words):
        raise ValueError(f"В облако не попали слова: {set(words) - placed}")
    cloud.to_file(str(OUTPUT / f"cloud-{number}.png"))


def main():
    documents = ast.literal_eval((ROOT / "data1.txt").read_text(encoding="utf-8"))
    cleaned = preprocess(documents)
    words, A = term_matrix(cleaned)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    V = Vt.T
    OUTPUT.mkdir(exist_ok=True)
    for j, terms in enumerate(cleaned, 1):
        print(j, " ".join(terms))
    with (OUTPUT / "matrix.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Термин", *range(1, len(documents) + 1)])
        for word, row in zip(words, A.astype(int)):
            writer.writerow([word, *row])

    print("Размер, сумма частот, сумма квадратов:", A.shape, A.sum(), (A**2).sum())
    print("Сингулярные числа:", s.round(5))
    for k in range(2):
        u, v = U[:, k], V[:, k]
        # Ориентируем пару так, чтобы главный вес слова был положительным.
        if u[np.abs(u).argmax()] < 0:
            u *= -1
            v *= -1
        share = s[k]**2 / (s**2).sum()
        print(f"Компонента {k+1}, доля суммы квадратов {share:.3%}")
        for i in top_five(u):
            print(f"{words[i]}  {u[i]:.6f}")
        for j in top_five(v):
            print(f"№ {j+1}  {v[j]:.6f}  {documents[j]}")
        save_cloud(words, u, k + 1)

    np.testing.assert_allclose((U * s) @ Vt, A, atol=1e-12)


if __name__ == "__main__":
    main()
