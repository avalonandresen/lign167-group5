import os
import pandas as pd
from sklearn.model_selection import train_test_split
import emoji
from src.config import TRAIN_PATH, TEST_PATH, SPLIT_DIR, VAL_FRACTION, SEED, DEMOJIZE


def clean_text(text):
    # Prepare a tweet for BERT. Used by all three techniques so preprocessing matches.
    # Converts emojis to words (e.g. 🙃 -> " upside-down face "), since BERT's vocabulary turns most emojis into [UNK]."""
    if DEMOJIZE:
        text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")
    return text


def load_raw():
    # Load the original CSVs and give both the same two columns: text, label
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    # Make sure that both files have same column names, as they slightly differed
    train = train.rename(columns={"tweet": "text", "sarcastic": "label"})
    test = test.rename(columns={"sarcastic": "label"})

    # Keep only what Subtask A needs
    train = train[["text", "label"]]
    test = test[["text", "label"]]

    # Drop any missing text from train & test CSVs
    train = train.dropna(subset=["text"]).reset_index(drop=True)
    test = test.dropna(subset=["text"]).reset_index(drop=True)
    return train, test


def make_splits():
    train, test = load_raw()
    train_split, val_split = train_test_split(
        train,
        test_size=VAL_FRACTION,
        # Make sure that sarcastic ratio is the same in train and test sets
        stratify=train["label"],
        random_state=SEED,
    )
    # Making specific directory for generated split CSVs
    os.makedirs(SPLIT_DIR, exist_ok=True)
    train_split.to_csv(f"{SPLIT_DIR}/train.csv", index=False)
    val_split.to_csv(f"{SPLIT_DIR}/val.csv", index=False)
    test.to_csv(f"{SPLIT_DIR}/test.csv", index=False)
    return train_split, val_split, test

# Reading new CSV files to perform each portion of the process


def load_splits():
    train = pd.read_csv(f"{SPLIT_DIR}/train.csv")
    val = pd.read_csv(f"{SPLIT_DIR}/val.csv")
    test = pd.read_csv(f"{SPLIT_DIR}/test.csv")
    return train, val, test
