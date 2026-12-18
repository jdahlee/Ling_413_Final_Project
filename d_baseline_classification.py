import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from program_params import (
    CATEGORIZATION_COUNTRIES,
    COUNTRY_CODE_COLUMN_TITLE,
    MIN_DOC_FREQ,
    RANDOM_SEED,
    RESULTS_FOLDER,
    TEST_COUNTRY_WORD_FREQUENCY_DATA_FOLDER,
    TRAIN_COUNTRY_WORD_FREQUENCY_DATA_FOLDER,
)


def load_country_data(file: Path):
    df = pd.read_parquet(file)

    if df.empty:
        raise ValueError(f"No documents found in {file}")

    return df


def prepare_training_data(train_dir: Path):
    print("Preparing training data...")

    country_dfs = []
    vocabulary = set()

    for country_code in CATEGORIZATION_COUNTRIES:
        file = train_dir / f"train_{country_code}_word_counts.parquet"

        print(f"Loading training data for {country_code}...")
        df = load_country_data(file)

        word_cols = sorted(set(df.columns) - {COUNTRY_CODE_COLUMN_TITLE})
        df[word_cols] = df[word_cols].fillna(0).astype(int)
        doc_freq = (df[word_cols] > 0).sum(axis=0)
        country_vocabulary = doc_freq[doc_freq >= MIN_DOC_FREQ].index.tolist()

        print(
            f"{country_code}: retained {len(country_vocabulary)} "
            f"of {len(word_cols)} words"
        )

        df = df[country_vocabulary + [COUNTRY_CODE_COLUMN_TITLE]]

        vocabulary.update(country_vocabulary)
        country_dfs.append(df)

    if not country_dfs:
        raise ValueError("No training country data found")

    combined_df = pd.concat(country_dfs, ignore_index=True)
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    combined_df.to_parquet(
        Path(RESULTS_FOLDER, "combined_training_data.parquet"), index=False
    )

    vocabulary = sorted(vocabulary)
    combined_df[vocabulary] = combined_df[vocabulary].fillna(0).astype(int)

    counts = csr_matrix(combined_df[vocabulary].to_numpy())
    labels = combined_df[COUNTRY_CODE_COLUMN_TITLE]

    print(f"Training documents: {counts.shape[0]}")
    print(f"Training vocabulary size: {len(vocabulary)}")

    return counts, labels, vocabulary


def prepare_test_data(test_dir: Path, vocabulary: list):
    print("Preparing testing data...")

    country_dfs = []

    for country_code in CATEGORIZATION_COUNTRIES:
        file = test_dir / f"test_{country_code}_word_counts.parquet"

        print(f"Loading testing data for {country_code}...")

        df = load_country_data(file)
        df = df.reindex(
            columns=vocabulary + [COUNTRY_CODE_COLUMN_TITLE],
            fill_value=0,
        )

        df[vocabulary] = df[vocabulary].fillna(0).astype(int)

        country_dfs.append(df)

    if not country_dfs:
        raise ValueError("No testing country data found")

    combined_df = pd.concat(country_dfs, ignore_index=True)
    combined_df.to_parquet(
        Path(RESULTS_FOLDER, "combined_testing_data.parquet"), index=False
    )

    counts = csr_matrix(combined_df[vocabulary].to_numpy())
    labels = combined_df[COUNTRY_CODE_COLUMN_TITLE]
    print(f"Testing documents: {counts.shape[0]}")

    return counts, labels


def save_top_terms(classifier, vocabulary, output_path: Path, top_n: int = 50):
    vocab = np.asarray(vocabulary)
    classes = classifier.classes_
    coefs = classifier.coef_

    # Binary classification: sklearn stores a single row of coefficients
    # for classes_[1]. Positive values favor classes_[1], negative favor classes_[0].
    if len(classes) == 2:
        coefs = np.vstack([-coefs[0], coefs[0]])

    with open(output_path, mode="w", encoding="utf-8") as f:
        for class_label, class_coefs in zip(classes, coefs):
            top_idx = np.argsort(class_coefs)[::-1][:top_n]

            f.write(f"=== {class_label} ===\n")
            for rank, idx in enumerate(top_idx, start=1):  # noqa: FURB122
                f.write(f"{rank:>3}. {vocab[idx]:<30} {class_coefs[idx]:.4f}\n")
            f.write("\n")


def train_test_baseline_classifier():
    print("Beginning country classification...")

    train_dir = Path(TRAIN_COUNTRY_WORD_FREQUENCY_DATA_FOLDER)
    test_dir = Path(TEST_COUNTRY_WORD_FREQUENCY_DATA_FOLDER)

    x_train_counts, y_train, vocabulary = prepare_training_data(train_dir)
    x_test_counts, y_test = prepare_test_data(test_dir, vocabulary)

    print("Fitting TF-IDF transformer...")
    transformer = TfidfTransformer()
    x_train = transformer.fit_transform(x_train_counts)
    x_test = transformer.transform(x_test_counts)

    print("Training Logistic Regression classifier...")
    classifier = LogisticRegression(
        max_iter=100000,
        random_state=RANDOM_SEED,
    )
    classifier.fit(x_train, y_train)

    print("Predicting testing countries...")
    y_pred = classifier.predict(x_test)

    print("Generating classification report...")
    report = classification_report(
        y_test,
        y_pred,
        labels=classifier.classes_,
        zero_division=0,
    )
    country_labels = sorted(y_test.unique())
    confusion_matrix_results = confusion_matrix(
        y_test, y_pred, labels=country_labels, normalize="true"
    )
    confusion_matrix_df = pd.DataFrame(
        confusion_matrix_results, index=country_labels, columns=country_labels
    )

    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    top_terms_file = "baseline_top_terms.txt"
    top_terms_path = Path(RESULTS_FOLDER, top_terms_file)
    save_top_terms(classifier, vocabulary, top_terms_path, top_n=10)
    print(f"Top terms per country written to {top_terms_path}")

    baseline_results_file = "baseline_results.txt"
    baseline_results_path = Path(RESULTS_FOLDER, baseline_results_file)
    with open(baseline_results_path, mode="w") as file:
        file.write(report)
        file.write("\n\n\n")
        file.write(confusion_matrix_df.to_string())
    print(
        f"Finished baseline country classification, results output to {baseline_results_path}"
    )


if __name__ == "__main__":
    train_test_baseline_classifier()
