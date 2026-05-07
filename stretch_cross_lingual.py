import unicodedata

import pandas as pd
import spacy
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import arabic_reshaper
from bidi.algorithm import get_display

from transformers import (
    pipeline as hf_pipeline,
    AutoTokenizer,
    AutoModel
)

from sklearn.metrics.pairwise import cosine_similarity


def load_data(filepath="data/climate_articles.csv"):
    """
    Load dataset.
    """

    return pd.read_csv(filepath)


def explore_data(df):
    """
    Explore dataset statistics.
    """

    shape = df.shape

    lang_counts = (
        df["language"]
        .value_counts()
        .to_dict()
    )

    category_counts = (
        df["category"]
        .value_counts()
        .to_dict()
    )

    text_lengths = df["text"].apply(
        lambda x: len(str(x).split())
    )

    text_length_stats = {
        "mean": text_lengths.mean(),
        "min": text_lengths.min(),
        "max": text_lengths.max()
    }

    return {
        "shape": shape,
        "lang_counts": lang_counts,
        "category_counts": category_counts,
        "text_length_stats": text_length_stats
    }


def preprocess_text(text, nlp):
    """
    Preprocess text.
    """

    normalized_text = unicodedata.normalize(
        "NFC",
        text
    )

    doc = nlp(normalized_text)

    tokens = []

    for token in doc:

        if (
            not token.is_punct
            and not token.is_space
        ):

            tokens.append(
                token.lemma_.lower()
            )

    return tokens


def extract_spacy_entities(df, nlp):
    """
    Extract spaCy entities.
    """

    english_df = df[
        df["language"] == "en"
    ]

    rows = []

    for _, row in english_df.iterrows():

        doc = nlp(row["text"])

        for ent in doc.ents:

            rows.append({
                "text_id": row["id"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    return pd.DataFrame(rows)


def extract_hf_entities(df, ner_pipeline):
    """
    Extract HF entities.
    """

    english_df = df[
        df["language"] == "en"
    ]

    rows = []

    for _, row in english_df.iterrows():

        entities = ner_pipeline(
            row["text"]
        )

        merged_entities = []

        for ent in entities:

            word = ent["word"]

            label = ent["entity"].split("-")[-1]

            if (
                word.startswith("##")
                and merged_entities
            ):

                merged_entities[-1][
                    "entity_text"
                ] += word[2:]

                merged_entities[-1][
                    "end_char"
                ] = ent["end"]

            else:

                merged_entities.append({
                    "text_id": row["id"],
                    "entity_text": word,
                    "entity_label": label,
                    "start_char": ent["start"],
                    "end_char": ent["end"]
                })

        rows.extend(merged_entities)

    return pd.DataFrame(rows)


def compare_ner_outputs(
    spacy_df,
    hf_df
):
    """
    Compare NER systems.
    """

    spacy_counts = (
        spacy_df["entity_label"]
        .value_counts()
        .to_dict()
    )

    hf_counts = (
        hf_df["entity_label"]
        .value_counts()
        .to_dict()
    )

    total_spacy = len(spacy_df)

    total_hf = len(hf_df)

    spacy_set = set(zip(
        spacy_df["text_id"],
        spacy_df["entity_text"]
    ))

    hf_set = set(zip(
        hf_df["text_id"],
        hf_df["entity_text"]
    ))

    both = spacy_set & hf_set

    spacy_only = spacy_set - hf_set

    hf_only = hf_set - spacy_set

    return {
        "spacy_counts": spacy_counts,
        "hf_counts": hf_counts,
        "total_spacy": total_spacy,
        "total_hf": total_hf,
        "both": both,
        "spacy_only": spacy_only,
        "hf_only": hf_only
    }


def evaluate_ner(
    predicted_df,
    gold_df
):
    """
    Evaluate NER.
    """

    gold_text_ids = set(
        gold_df["text_id"]
    )

    predicted_df = predicted_df[
        predicted_df["text_id"]
        .isin(gold_text_ids)
    ]

    predicted_set = set(zip(
        predicted_df["text_id"],
        predicted_df["entity_text"],
        predicted_df["entity_label"]
    ))

    gold_set = set(zip(
        gold_df["text_id"],
        gold_df["entity_text"],
        gold_df["entity_label"]
    ))

    true_positives = len(
        predicted_set & gold_set
    )

    precision = (
        true_positives / len(predicted_set)
        if len(predicted_set) > 0
        else 0
    )

    recall = (
        true_positives / len(gold_set)
        if len(gold_set) > 0
        else 0
    )

    if precision + recall > 0:

        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    else:

        f1 = 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def extract_multilingual_entities(
    df,
    multilingual_nlp
):
    """
    Extract Arabic entities.
    """

    arabic_df = df[
        df["language"] == "ar"
    ]

    rows = []

    for _, row in arabic_df.iterrows():

        doc = multilingual_nlp(
            row["text"]
        )

        for ent in doc.ents:

            rows.append({
                "text_id": row["id"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    return pd.DataFrame(rows)


def get_embedding(
    text,
    tokenizer,
    model
):
    """
    Generate multilingual embedding.
    """

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():

        outputs = model(**inputs)

    embedding = (
        outputs.last_hidden_state
        .mean(dim=1)
    )

    return embedding.numpy()[0]


if __name__ == "__main__":

    # ==================================
    # LOAD MODELS
    # ==================================

    nlp = spacy.load(
        "en_core_web_sm"
    )

    multilingual_nlp = spacy.load(
        "xx_ent_wiki_sm"
    )

    hf_ner = hf_pipeline(
        "ner",
        model="dslim/bert-base-NER"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        "bert-base-multilingual-cased"
    )

    model = AutoModel.from_pretrained(
        "bert-base-multilingual-cased"
    )

    # ==================================
    # LOAD DATA
    # ==================================

    df = load_data()

    summary = explore_data(df)

    print("\nDATA SUMMARY")

    print(f"Shape: {summary['shape']}")

    print(
        f"Languages: "
        f"{summary['lang_counts']}"
    )

    print(
        f"Categories: "
        f"{summary['category_counts']}"
    )

    print(
        f"Text length stats: "
        f"{summary['text_length_stats']}"
    )

    # ==================================
    # PREPROCESSING
    # ==================================

    sample_row = df[
        df["language"] == "en"
    ].iloc[0]

    sample_tokens = preprocess_text(
        sample_row["text"],
        nlp
    )

    print("\nSAMPLE PREPROCESSING")

    print(sample_tokens[:10])

    # ==================================
    # SPACY NER
    # ==================================

    spacy_entities = (
        extract_spacy_entities(
            df,
            nlp
        )
    )

    print(
        f"\nspaCy entities: "
        f"{len(spacy_entities)} total"
    )

    # ==================================
    # HF NER
    # ==================================

    hf_entities = extract_hf_entities(
        df,
        hf_ner
    )

    print(
        f"HF entities: "
        f"{len(hf_entities)} total"
    )

    # ==================================
    # COMPARE SYSTEMS
    # ==================================

    comparison = compare_ner_outputs(
        spacy_entities,
        hf_entities
    )

    print("\nNER COMPARISON")

    print(
        f"Both systems: "
        f"{len(comparison['both'])}"
    )

    print(
        f"spaCy-only: "
        f"{len(comparison['spacy_only'])}"
    )

    print(
        f"HF-only: "
        f"{len(comparison['hf_only'])}"
    )

    # ==================================
    # EVALUATION
    # ==================================

    gold = pd.read_csv(
        "data/gold_entities.csv"
    )

    spacy_metrics = evaluate_ner(
        spacy_entities,
        gold
    )

    print("\nSPACY EVALUATION")

    print(spacy_metrics)

    hf_metrics = evaluate_ner(
        hf_entities,
        gold
    )

    print("\nHF EVALUATION")

    print(hf_metrics)

    # ==================================
    # ARABIC NER
    # ==================================

    multilingual_entities = (
        extract_multilingual_entities(
            df,
            multilingual_nlp
        )
    )

    print(
        "\nMULTILINGUAL ARABIC NER"
    )

    print(
        f"Arabic entities extracted: "
        f"{len(multilingual_entities)}"
    )

    print(
        multilingual_entities.head()
    )

    # ==================================
    # CROSS-LINGUAL EMBEDDINGS
    # ==================================

    english_df = df[
        df["language"] == "en"
    ].head(10)

    arabic_df = df[
        df["language"] == "ar"
    ].head(10)

    english_embeddings = []

    for text in english_df["text"]:

        embedding = get_embedding(
            text,
            tokenizer,
            model
        )

        english_embeddings.append(
            embedding
        )

    arabic_embeddings = []

    for text in arabic_df["text"]:

        embedding = get_embedding(
            text,
            tokenizer,
            model
        )

        arabic_embeddings.append(
            embedding
        )

    # ==================================
    # SIMILARITY MATRIX
    # ==================================

    similarity_matrix = cosine_similarity(
        english_embeddings,
        arabic_embeddings
    )

    print(
        "\nSimilarity matrix shape:"
    )

    print(similarity_matrix.shape)

    # ==================================
    # LABELS
    # ==================================

    english_labels = [
        text[:40] + "..."
        for text in english_df["text"]
    ]

    arabic_labels = [
        text[:40] + "..."
        for text in arabic_df["text"]
    ]

    # ==================================
    # HEATMAP
    # ==================================

    plt.figure(figsize=(14, 12))

    sns.heatmap(
        similarity_matrix,
        xticklabels=arabic_labels,
        yticklabels=english_labels,
        cmap="YlGnBu"
    )

    plt.title(
        "Cross-Lingual Similarity Heatmap"
    )

    plt.xlabel("Arabic Texts")

    plt.ylabel("English Texts")

    plt.tight_layout()

    plt.savefig("heatmap.png")

    print(
        "\nHeatmap saved as "
        "heatmap.png"
    )

    plt.close()
