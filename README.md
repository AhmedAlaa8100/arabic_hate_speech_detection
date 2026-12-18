# Arabic Hate Speech Detection with MARBERT

Binary classification of Arabic social-media posts (hate speech or not) by fine-tuning
[MARBERT](https://huggingface.co/UBC-NLP/MARBERT) with PyTorch and Hugging Face Transformers.

The main lesson of the project: on the natural class balance the model looked strong on accuracy and
weighted F1 while recalling only 9% of hateful posts. Rebalancing the data, not a special loss, is what fixed it.

## Results

All figures below are on the held-out test set (7,500 posts) and come from `evaluation.log` and
`threshold_tuning.log`, except where noted.

### Class balance before and after

| Training split | Not hate | Hate | Hate share |
|---|---:|---:|---:|
| Natural balance | 33,735 | 1,265 | 3.6% |
| Rebalanced | 23,411 | 11,589 | 33.1% |

On the natural split, weighted F1 reached 0.94 to 0.95 while hate-speech recall was 9%
(per-class figure from the run's classification report, not stored in the logs).

### Loss comparison (rebalanced data, MARBERT, decision threshold 0.3, best checkpoint)

| Loss | Accuracy | Weighted precision | Weighted F1 |
|---|---:|---:|---:|
| Standard cross-entropy | 0.870 | 0.878 | **0.872** |
| Weighted cross-entropy | 0.865 | 0.869 | 0.866 |
| Focal loss (gamma 2) | 0.863 | 0.869 | 0.864 |

Once the data was rebalanced, plain cross-entropy matched or beat both imbalance-aware losses.
Hate-speech F1 after rebalancing: 0.82 (from the per-class classification report).

### Threshold tuning

Sweeping the decision threshold moved weighted F1 only from 0.864 (threshold 0.3) to 0.868
(best threshold, 0.45).

### Encoders

MARBERT was compared with AraBERT and XLM-RoBERTa and performed best; this repository contains the MARBERT runs.

## Data

- Source: [`manueltonneau/arabic-hate-speech-superset`](https://huggingface.co/datasets/manueltonneau/arabic-hate-speech-superset),
  a multi-source superset, primarily Twitter.
- The loader reads a cleaned CSV, `cleaned_data.csv`, from the project root (columns `text` and `labels`).
  It is not committed to the repository.
- Rebalancing: keep every hateful post and randomly sample non-hateful posts to a total of 50,000 (`random_state=42`),
  then shuffle and split 70/15/15 into 35,000 / 7,500 / 7,500 posts.
- During training, a `WeightedRandomSampler` can additionally oversample the minority class (`use_sampler`).

## Model and training

| Setting | Value |
|---|---|
| Encoder | `UBC-NLP/MARBERT`, 163M parameters, all fine-tuned |
| Head | pooled `[CLS]` output, dropout 0.1, linear layer (Xavier init) |
| Max sequence length | 128 tokens |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 1e-5 (chosen after a sweep from 1e-7 to 5e-4, see `lr_tuning.log`) |
| Schedule | linear warmup (80 steps) and decay |
| Batch size / epochs | 12 / 5, early stopping patience 3 |
| Precision | mixed precision on CUDA |
| Seed | 42 |
| Losses available | `ce`, `weighted` (inverse-frequency class weights), `focal` (alpha 1, gamma 2) |

## Repository layout

```
main.py                   Entry point: train, evaluate or predict
config.json               Run configuration (overrides the defaults in src/config.py)
evaluate_with_tuning.py   Threshold sweep on the test set; picks the best threshold by F1
compare_epochs.py         Evaluates every saved epoch checkpoint and the best model
src/
  config.py               Defaults and paths (models/, results/)
  dataset.py              CSV loading, rebalancing, splits, sampler, class weights
  model.py                MARBERT classifier and checkpoint management
  losses.py               Focal and weighted cross-entropy losses
  train.py                Training loop with mixed precision and early stopping
  evaluate.py             Metrics, confusion matrix, error analysis
  utils.py                Logging and device helpers
evaluation.log            Results of every evaluation run
threshold_tuning.log      Threshold sweeps
lr_tuning.log             Learning-rate sweep
```

## Usage

```bash
pip install -r requirements.txt

# place cleaned_data.csv in the project root, then:
python main.py --mode train
python main.py --mode evaluate
python main.py --mode predict --text "النص هنا"

# optional overrides
python main.py --mode train --batch-size 12 --learning-rate 1e-5 --epochs 5 --dropout-rate 0.1
python main.py --mode train --freeze-bert

# analysis scripts
python evaluate_with_tuning.py
python compare_epochs.py
```

Set `loss_function` (`ce`, `weighted` or `focal`), `use_sampler` and `threshold` in `config.json`.
Checkpoints are written to `models/` and plots and metrics to `results/`.

## Limitations

- The rebalanced test set is 33% hateful, far above the 3.6% of the natural split, so precision on real traffic would be lower.
- The 9% recall and the later figures were measured on differently balanced test sets; they show the direction of the fix, not a like-for-like gain.
- The threshold sweep is scored on the test set, which makes the tuned figure slightly optimistic; a validation-set sweep would be cleaner.
- Every run used one seed, so the small differences between losses may fall within seed variance.
- The data is mostly Twitter, and the superset merges source datasets with different definitions of hate speech.
