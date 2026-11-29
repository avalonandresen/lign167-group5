"""Shared settings for all three fine-tuning techniques.
Change values here (not in notebooks) so every model uses the same settings,
and everyone tell the group when you do."""

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
# BERT-base (110M parameters): so it's fast enough to train on a laptop or DataHub.
# "uncased" lowercases all text before tokenizing.
MODEL_NAME = "google-bert/bert-base-cased"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# Fixes randomness (data shuffling, initial weights) so the same code gives
# the same results and the three techniques can be compared fairly.
SEED = 42

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# iSarcasmEval files (English). Defined once so every notebook uses the same paths.
TRAIN_PATH = "data/train.En.csv"  # 3,468 tweets (867 sarcastic)
# Subtask A test set: 1,400 tweets (200 sarcastic)
TEST_PATH = "data/task_A_En_test.csv"

# Where the train/validation/test splits are saved, so everyone loads the identical split.
SPLIT_DIR = "data/splits"

# Share of the training set held out for validation (~520 tweets). Used to pick
# the best epoch and to find the heuristics the model relies on (adversarial training).
VAL_FRACTION = 0.15

# Convert emojis to words (e.g. 🙃 -> "upside-down face") before tokenizing,
# since BERT's vocabulary turns most emojis into [UNK].
DEMOJIZE = True

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
# Max tokens per tweet. BERT allows 512, but tweets average ~19 words,
# so 128 covers nearly all of them and saves memory and time.
MAX_LENGTH = 128

# Step size for updating weights. The BERT paper recommends 2e-5 to 5e-5;
# small values avoid erasing what BERT learned in pretraining.
LEARNING_RATE = 1e-5

# Tweets per training step. 16 is a standard BERT choice;
# use 8 on an 8 GB laptop if you run out of memory.
BATCH_SIZE = 8

# Penalizes large weights to reduce overfitting.
WEIGHT_DECAY = 0.01

# Passes through the training data. The BERT paper uses 2-4; more risks
# overfitting on a small dataset. The best epoch (on validation) is kept.
NUM_EPOCHS = 5

# Keep the epoch with the best validation MCC (not the lowest loss): the lowest-loss
# epoch tended to predict everything as non-sarcastic.
METRIC_FOR_BEST_MODEL = "eval_mcc"

# Stop training if validation MCC doesn't improve for this many epochs.
EARLY_STOPPING_PATIENCE = 2

# Decision threshold: predict "sarcastic" if P(sarcastic) >= this value.
# 0.5 is the default used for the main comparison across all three techniques.
CLASSIFICATION_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# PET (pattern-exploiting training)
# ---------------------------------------------------------------------------
# Pattern that turns each tweet into a fill-in-the-blank question for BERT.
# {text} is replaced by the tweet; BERT predicts the word at [MASK].
PET_PATTERN = "{text} The author's tone is [MASK]."

# Verbalizers: the word that stands for each label at the [MASK] position
# (1 = sarcastic, 0 = not sarcastic). Each must be a single token in BERT's vocabulary.
PET_VERBALIZERS = {1: "sarcastic", 0: "literal"}
