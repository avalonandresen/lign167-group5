# LIGN 167 Group 5: Sarcasm Detection with BERT

**Research question:** How do different fine-tuning techniques affect BERT's performance on sarcasm detection?

We compare three techniques on the iSarcasmEval dataset:
1. **Standard fine-tuning:** BERT with a classification head
2. **PET (pattern-exploiting training):** sarcasm detection reframed as a fill-in-the-blank task
3. **Adversarial training:** standard fine-tuning, then retraining with adversarial examples built from the model's errors

## Setup (everyone, once)

```bash
git clone https://github.com/avalonandresen/lign167-group5.git
cd lign167-group5
pip install -r requirements.txt
pip install nbdime
nbdime config-git --enable
```

## Repo structure

```
data/splits/     train/val/test splits everyone can use
src/             shared code (settings, data loading, evaluation)
notebooks/       one notebook per step, so we can run in order
results/         metrics and figures after notebooks are run
```

## Team

Agnes, Avalon, Cadie, Ghaida, Luisa, Neha

## Current Responsibilities (as of 11.23.26)

Step 1, Setup: Avalon & Luisa
 - We did do data cleaning and initial setup of files + repo

Step 2, Model 1 (Fine-tuned BERT): Neha

Step 3, Model 2 (PET): Ghaida

Step 4, Model 3 (Adversarial Model):
 - Adversarial dataset additions (“LLM-as-a-judge” step): Cadie
 - Adversarial model training: Agnes

Final step, Evaluation & Analysis: Luisa & Avalon