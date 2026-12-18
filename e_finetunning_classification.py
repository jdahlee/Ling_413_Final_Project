import os
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from program_params import (
    CATEGORIZATION_COUNTRIES,
    FINE_TUNE_EPOCHS,
    FINE_TUNE_MAX_LENGTH,
    FINE_TUNE_MODEL_NAME,
    RANDOM_SEED,
    RESULTS_FOLDER,
    TEST_PREPROCESSED_COUNTRY_CORPUS_FOLDER,
    TRAIN_PREPROCESSED_COUNTRY_CORPUS_FOLDER,
)


def load_country_documents(data_dir: str):
    texts = []
    labels = []

    for country_code in CATEGORIZATION_COUNTRIES:
        country_dir = Path(data_dir, country_code)

        print(f"Loading documents for {country_code} from {country_dir}...")

        for file in country_dir.glob("*.txt"):
            with open(file, encoding="utf-8") as f:
                text = f.read()

            if text.strip():
                texts.append(text)
                labels.append(country_code)

    return texts, labels


def prepare_datasets():
    train_texts, train_labels = load_country_documents(
        TRAIN_PREPROCESSED_COUNTRY_CORPUS_FOLDER
    )

    test_texts, test_labels = load_country_documents(
        TEST_PREPROCESSED_COUNTRY_CORPUS_FOLDER
    )

    (
        actual_train_texts,
        validation_texts,
        actual_train_labels,
        validation_labels,
    ) = train_test_split(
        train_texts,
        train_labels,
        test_size=0.1,
        random_state=RANDOM_SEED,
        stratify=train_labels,
    )

    sorted_countries = sorted(CATEGORIZATION_COUNTRIES)
    label2id = {country: i for i, country in enumerate(sorted_countries)}
    id2label = {i: country for country, i in label2id.items()}

    def create_dataset(texts, labels):
        return Dataset.from_dict(
            {
                "text": texts,
                "labels": [label2id[label] for label in labels],
            }
        )

    dataset = DatasetDict(
        {
            "train": create_dataset(actual_train_texts, actual_train_labels),
            "validation": create_dataset(validation_texts, validation_labels),
            "test": create_dataset(test_texts, test_labels),
        }
    )
    return dataset, label2id, id2label, test_labels


tokenizer = AutoTokenizer.from_pretrained(FINE_TUNE_MODEL_NAME)


def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=FINE_TUNE_MAX_LENGTH,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(
            labels,
            predictions,
            average="weighted",
        ),
    }


def train_test_bert_classifier():
    set_seed(RANDOM_SEED)

    print("Preparing datasets...")
    dataset, label2id, id2label, true_labels = prepare_datasets()
    print(f"Training documents: {len(dataset['train'])}")
    print(f"Testing documents: {len(dataset['test'])}")

    print("Tokenizing documents...")
    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
    )

    print("Loading pretrained model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        FINE_TUNE_MODEL_NAME,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    model_output_folder = Path(RESULTS_FOLDER, "bert_finetune_model")
    training_args = TrainingArguments(
        output_dir=str(model_output_folder),
        num_train_epochs=FINE_TUNE_EPOCHS,
        eval_strategy="epoch",
        seed=RANDOM_SEED,
    )
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Fine-tuning model...")
    trainer.train()

    print("Predicting testing countries...")
    predictions = trainer.predict(tokenized_datasets["test"])

    predicted_ids = np.argmax(
        predictions.predictions,
        axis=-1,
    )

    predicted_labels = [id2label[label_id] for label_id in predicted_ids]

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(label2id.keys()),
        zero_division=0,
    )
    confusion_matrix_results = confusion_matrix(
        true_labels, predicted_labels, labels=list(label2id.keys()), normalize="true"
    )
    confusion_matrix_df = pd.DataFrame(
        confusion_matrix_results,
        index=list(label2id.keys()),
        columns=list(label2id.keys()),
    )

    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    results_path = Path(
        RESULTS_FOLDER,
        "bert_finetune_results.txt",
    )
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(report)
        f.write("\n\n\n")
        f.write(confusion_matrix_df.to_string())

    trainer.save_model(str(model_output_folder))
    tokenizer.save_pretrained(str(model_output_folder))

    print(f"Results saved to {results_path}")
    print(f"Model saved to {model_output_folder}")


if __name__ == "__main__":
    train_test_bert_classifier()
