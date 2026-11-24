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
data/splits/     train/val/test splits everyone uses
src/             shared code (settings, data loading, evaluation)
notebooks/       one notebook per step, run in order
results/         metrics and figures
```

## Team workflow

- Run `git pull` before you start working.
- Commit small changes often, and push when done.
- Change shared settings only in `src/config.py`, and tell the group.
- Don't commit model checkpoints (they're in `.gitignore`).

## Team

Agnes, Avalon, Cadie, Ghaida, Luisa, Neha
>>>>>>> 6e6082e (Initial project setup: top-level folders, .gitignore, requirements, README)
