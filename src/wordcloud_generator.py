import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os

def load_stopwords(path):
    with open(path, 'r', encoding='utf-8') as f:
        return set(line.strip() for line in f)

def remove_stopwords(text, stopwords):
    if isinstance(text, str):
        return " ".join([w for w in text.split() if w not in stopwords])
    return text

def generate_wordcloud(data, pos_stop_path, neg_stop_path):
    stopword_pos = load_stopwords(pos_stop_path)
    stopword_neg = load_stopwords(neg_stop_path)

    df_pos = data[data["pred_sentimen"] == "Positive"].copy()
    df_neg = data[data["pred_sentimen"] == "Negative"].copy()

    df_pos["clean_text_sw"] = df_pos["clean_text"].apply(lambda x: remove_stopwords(x, stopword_pos))
    df_neg["clean_text_sw"] = df_neg["clean_text"].apply(lambda x: remove_stopwords(x, stopword_neg))

    os.makedirs("outputs", exist_ok=True)

    for label, df_wc in [("Positive", df_pos), ("Negative", df_neg)]:
        text = " ".join(df_wc["clean_text_sw"])
        wc = WordCloud(width=800, height=400, background_color="white").generate(text)

        plt.figure(figsize=(10,5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Word Cloud - {label}")

        plt.savefig(f"outputs/wordcloud_{label}.png", dpi=300, bbox_inches='tight')
        plt.close()