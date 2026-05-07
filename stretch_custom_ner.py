"""
Module 6 Week A — Stretch: Custom NER Rules

"""
import spacy
from spacy.pipeline import EntityRuler
import pandas as pd


# Load dataset

def load_data(filepath="data/climate_articles.csv"):
    return pd.read_csv(filepath)



# Add EntityRuler

def add_climate_ruler(nlp, position="before"):

    if position == "before":
        ruler = nlp.add_pipe("entity_ruler", before="ner")
    else:
        ruler = nlp.add_pipe("entity_ruler", after="ner")

    patterns = [
        
        {"label": "CLIMATE_EVENT", "pattern": "COP28"},
        {"label": "POLICY", "pattern": "Paris Agreement"},
       
        {"label": "REPORT", "pattern": "IPCC AR6"},
        {"label": "CLIMATE_EVENT", "pattern": "COP27"},
        {"label": "ORG", "pattern": "IPCC"},
        {"label": "ORG", "pattern": "UNFCCC"},
        {"label": "REPORT", "pattern": "Sixth Assessment Report"},

       
        {"label": "THRESHOLD", "pattern": "2°C target"},
        {"label": "THRESHOLD", "pattern": "1.5 degrees Celsius"},
        {"label": "POLICY", "pattern": "National Climate Change Policy"},
    ]
    ruler.add_patterns(patterns)
    return nlp

# Extract entities

def extract_entities(df, nlp):
    rows = []

    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = row["text"]

        doc = nlp(text)

        for ent in doc.ents:
            rows.append({
                "text_id": text_id,
                "entity_text": ent.text,
                "entity_label": ent.label_
            })

    return pd.DataFrame(rows)


# Evaluate NER

def evaluate_ner(predicted_df, gold_df):
    standard_labels = {
        "ORG", "GPE", "DATE", "LAW", "MONEY",
        "PERSON", "QUANTITY", "LOC", "EVENT", "WORK_OF_ART"
    }

    predicted_df = predicted_df[predicted_df["entity_label"].isin(standard_labels)]
    gold_df = gold_df[gold_df["entity_label"].isin(standard_labels)]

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

    tp = len(predicted_set & gold_set)

    recall = tp / len(gold_set) if len(gold_set) else 0
    precision = tp / len(predicted_set) if len(predicted_set) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# Compare before/after counts

def compare_counts(base_df, custom_df):
    return {
        "base_total": len(base_df),
        "custom_total": len(custom_df),
        "base_counts": base_df["entity_label"].value_counts().to_dict(),
        "custom_counts": custom_df["entity_label"].value_counts().to_dict(),
    }

if __name__ == "__main__":
    df = load_data()
    gold = pd.read_csv("data/gold_entities.csv")

    # ---------------- BASE spaCy ----------------
    nlp_base = spacy.load("en_core_web_sm")
    base_entities = extract_entities(df, nlp_base)
    base_metrics = evaluate_ner(base_entities, gold)

    print("\n BASE spaCy")
    print(f"Entities: {len(base_entities)}")
    print(f"Metrics: {base_metrics}")

    # ---------------- RULER BEFORE ----------------
    nlp_before = spacy.load("en_core_web_sm")
    nlp_before = add_climate_ruler(nlp_before, position="before")
    before_entities = extract_entities(df, nlp_before)
    before_metrics = evaluate_ner(before_entities, gold)

    print("\n BEFORE NER")
    print(f"Entities: {len(before_entities)}")
    print(f"Metrics: {before_metrics}")

    # ---------------- RULER AFTER ----------------
    nlp_after = spacy.load("en_core_web_sm")
    nlp_after = add_climate_ruler(nlp_after, position="after")
    after_entities = extract_entities(df, nlp_after)
    after_metrics = evaluate_ner(after_entities, gold)

    print("\n AFTER NER ")
    print(f"Entities: {len(after_entities)}")
    print(f"Metrics: {after_metrics}")

    # ---------------- COMPARISON ----------------
    comparison_before = compare_counts(base_entities, before_entities)
    comparison_after = compare_counts(base_entities, after_entities)

    print("\nComparison: Base vs Before")
    print(comparison_before)

    print("\nComparison: Base vs After")
    print(comparison_after)