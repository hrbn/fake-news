# Fake news classification with DistilBERT and LoRA

A binary classifier that labels news articles as fake or real. It fine-tunes [DistilBERT](https://huggingface.co/docs/transformers/en/model_doc/distilbert) (`distilbert-base-uncased`) on the [WELFake dataset](https://zenodo.org/records/4561253) using [LoRA](https://arxiv.org/abs/2106.09685) via Hugging Face [PEFT](https://github.com/huggingface/peft), which trains about 1% of the model's parameters.

## Results

Metrics on a held-out test set of 2,000 articles:

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 97.25% |
| Precision | 98.29% |
| Recall    | 96.25% |
| F1        | 97.26% |

Precision, recall and F1 are computed for label 1 as the positive class. Confusion matrix on the test set:

|                  | Predicted 0 | Predicted 1 |
| ---------------- | ----------- | ----------- |
| **Actual 0**     | 969         | 17          |
| **Actual 1**     | 38          | 976         |

> [!WARNING]
> The notebook maps label 0 to FAKE and label 1 to REAL, following the dataset's documentation. The data suggests the reverse: 21,270 of the 21,289 articles with a `(Reuters)` dateline, the dataset's main source of real news, have label 0. Read label 0 as real and label 1 as fake until the mapping is fixed. Under that reading, the model passes 38 fake articles as real and flags 17 real ones as fake.

Training stopped early after 1,408 steps (about 3.75 of 5 epochs) and took roughly 8.5 minutes on an Apple Silicon GPU (MPS). The full notebook runs in about 11.5 minutes.

The sampling and data splits aren't seeded, so expect results to move by a few tenths of a point between runs.

## Method

**Data.** WELFake combines about 72,000 articles from Kaggle, McIntire, Reuters and BuzzFeed Political. The notebook removes 8,456 duplicates and 557 rows with a missing title or body, then draws a balanced sample of 5,000 articles per label. Text is lowercased and split 60/20/20 into train (6,000), validation (2,000) and test (2,000) sets. Only the article body is used as input. Inputs are truncated to DistilBERT's 512-token limit.

**Model.** LoRA adapters are applied to the query, key and value projections of every attention layer. That leaves 702,722 trainable parameters out of 67.7 million.

| Setting               | Value                         |
| --------------------- | ----------------------------- |
| Base model            | `distilbert/distilbert-base-uncased` |
| LoRA rank (`r`)       | 4                             |
| LoRA alpha            | 32                            |
| LoRA dropout          | 0.01                          |
| Target modules        | `q_lin`, `k_lin`, `v_lin`     |
| Optimizer             | AdamW, learning rate 1e-4     |
| Scheduler             | Linear decay, no warmup       |
| Batch size            | 16                            |
| Max epochs            | 5                             |
| Weight decay          | 0.01                          |
| Evaluation interval   | Every 128 steps               |
| Early stopping        | Patience of 3 evaluations on validation F1 |

The checkpoint with the best validation F1 is restored at the end of training.

## Getting started

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- [Git LFS](https://git-lfs.com/), for the 245 MB dataset

A GPU helps but isn't required. The notebook was developed on Apple Silicon and should also run on CUDA or CPU, though CPU training will be much slower.

### Setup

```bash
git lfs install
git clone https://github.com/hrbn/fake-news-lora-finetune.git
cd fake-news-lora-finetune
uv sync
```

If you cloned before installing Git LFS, `data/WELFake_Dataset.csv` will be a small pointer file. Run `git lfs pull` to fetch the real data.

### Run the notebook

```bash
uv run jupyter notebook fake-news.ipynb
```

Run the cells in order. Checkpoints go to `output/`, and the final model is saved to `output/model`. Both are ignored by Git.

To run on Google Colab, uncomment the Drive mount and `pip install -r requirements.txt` cells at the top of the notebook and adjust the paths.

## Project structure

```
.
├── data/
│   └── WELFake_Dataset.csv   # WELFake dataset (Git LFS)
├── fake-news.ipynb           # Data prep, training and evaluation
├── src/fake_news/            # Package stub
├── pyproject.toml            # Project metadata and dependencies
├── uv.lock                   # Locked dependency versions
└── requirements.txt          # pip-compatible dependency list
```

## Limitations

The model learns what separates the fake and real articles in WELFake, which may come down to source-specific style (Reuters datelines, for example) as much as anything about truthfulness. It hasn't been tested on articles from other sources or time periods, and it shouldn't be used as a fact-checking tool.

## Next steps

- Analyze misclassified articles for patterns.
- Add explainability, such as token attributions, to show what drives each prediction.
- Build a small app that classifies pasted text or a URL.

## Citation

The dataset comes from:

> Pawan Kumar Verma, Prateek Agrawal, and Radu Prodan. "WELFake dataset for fake news detection in text data." *IEEE Transactions on Computational Social Systems*, 2021. doi: [10.1109/TCSS.2021.3068519](https://doi.org/10.1109/TCSS.2021.3068519). Data: [10.5281/zenodo.4561253](https://doi.org/10.5281/zenodo.4561253).
