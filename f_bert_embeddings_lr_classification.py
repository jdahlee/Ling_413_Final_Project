import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from program_params import (
    BERT_LR_BATCH_SIZE,
    BERT_LR_MAX_LENGTH,
    BERT_LR_MODEL_NAME,
    CATEGORIZATION_COUNTRIES,
    RANDOM_SEED,
    RESULTS_FOLDER,
    TEST_PREPROCESSED_COUNTRY_CORPUS_FOLDER,
    TORCH_DEVICE,
    TRAIN_PREPROCESSED_COUNTRY_CORPUS_FOLDER,
)


def load_country_documents(data_dir):
    texts = []
    labels = []

    for country_code in CATEGORIZATION_COUNTRIES:
        country_dir = Path(data_dir, country_code)

        if not country_dir.exists():
            raise FileNotFoundError(f"Country directory not found: {country_dir}")

        print(f"Loading documents for {country_code}...")
        for file in sorted(country_dir.glob("*.txt")):
            with open(file, encoding="utf-8") as f:
                text = f.read()

            if text.strip():
                texts.append(text)
                labels.append(country_code)

    return texts, labels


def get_embeddings(texts, tokenizer, model, device):
    embedding_holder = []
    model.eval()

    print(f"Generating embeddings for {len(texts)} documents...")
    with torch.no_grad():
        for start in range(0, len(texts), BERT_LR_BATCH_SIZE):
            batch_texts = texts[start : start + BERT_LR_BATCH_SIZE]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=BERT_LR_MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}

            outputs = model(**encoded)
            last_four_layers = outputs.hidden_states[-4:]
            cls_embeddings = torch.stack(
                [layer[:, 0, :] for layer in last_four_layers]
            ).mean(dim=0)
            embedding_holder.append(cls_embeddings.cpu().numpy())

            if (start // BERT_LR_BATCH_SIZE + 1) % 100 == 0:
                print(
                    f"Processed {min(start + BERT_LR_BATCH_SIZE, len(texts))}"
                    f" / {len(texts)} documents"
                )

    embeddings = np.vstack(embedding_holder)
    print(f"Embedding dimensions: {embeddings.shape}")

    return embeddings


def train_test_bert_embedding_classifier():

    print("Preparing datasets...")
    train_texts, train_labels = load_country_documents(
        TRAIN_PREPROCESSED_COUNTRY_CORPUS_FOLDER
    )
    test_texts, test_labels = load_country_documents(
        TEST_PREPROCESSED_COUNTRY_CORPUS_FOLDER
    )

    print(f"Training documents: {len(train_texts)}")
    print(f"Testing documents: {len(test_texts)}")

    print("Loading pretrained BERT model...")
    tokenizer = AutoTokenizer.from_pretrained(BERT_LR_MODEL_NAME)
    device = torch.device(TORCH_DEVICE)
    model = AutoModel.from_pretrained(
        BERT_LR_MODEL_NAME,
        output_hidden_states=True,
    ).to(device)

    print("Generating training embeddings...")
    x_train = get_embeddings(train_texts, tokenizer, model, device)
    print("Generating testing embeddings...")
    x_test = get_embeddings(test_texts, tokenizer, model, device)

    print("Standardizing embeddings...")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    print("Training Logistic Regression...")
    classifier = LogisticRegression(
        max_iter=100000,
        random_state=RANDOM_SEED,
    )
    classifier.fit(x_train, train_labels)

    print("Predicting testing countries...")
    predictions = classifier.predict(x_test)

    report = classification_report(
        test_labels,
        predictions,
        labels=sorted(CATEGORIZATION_COUNTRIES),
        zero_division=0,
    )
    confusion_matrix_results = confusion_matrix(
        test_labels,
        predictions,
        labels=sorted(CATEGORIZATION_COUNTRIES),
        normalize="true",
    )
    confusion_matrix_df = pd.DataFrame(
        confusion_matrix_results,
        index=sorted(CATEGORIZATION_COUNTRIES),
        columns=sorted(CATEGORIZATION_COUNTRIES),
    )

    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    results_path = Path(
        RESULTS_FOLDER,
        "bert_embeddings_lr_results.txt",
    )
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(report)
        f.write("\n\n\n")
        f.write(confusion_matrix_df.to_string())

    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    train_test_bert_embedding_classifier()
