# Fake news classification with BERT and LoRA

A binary classifier that labels news articles as real or fake. It fine-tunes [BERT](https://huggingface.co/docs/transformers/en/model_doc/bert) (`bert-base-uncased`) on the [WELFake dataset](https://zenodo.org/records/4561253) using [LoRA](https://arxiv.org/abs/2106.09685) via Hugging Face [PEFT](https://github.com/huggingface/peft), which trains about 0.2% of the model's parameters.

## Results

Metrics on a held-out test set of 2,000 articles (1,114 real, 886 fake):

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 96.75% |
| Precision | 96.91% |
| Recall    | 95.71% |
| F1        | 96.31% |

Precision, recall and F1 treat fake (label 1) as the positive class. Confusion matrix on the test set:

|                  | Predicted real | Predicted fake |
| ---------------- | -------------- | -------------- |
| **Actual real**  | 1,087          | 27             |
| **Actual fake**  | 38             | 848            |


## Method

**Data.** WELFake combines about 72,000 articles from Kaggle, McIntire, Reuters and BuzzFeed Political. In the CSV, label 0 is real and label 1 is fake. The Zenodo documentation has this backwards. The notebook removes 8,456 duplicates and 557 rows with a missing title or body. It then strips source markers that give away the label: Reuters and CNN datelines, image credits, 21st Century Wire boilerplate, "[VIDEO]" and "WATCH:" tags, and outlet names at the end of titles such as " - Breitbart". The 529 articles with a blank body (528 of them fake) are dropped, leaving 62,588 articles.

To keep training short, the notebook trains on a random sample of 10,000 of these articles (5,558 real, 4,442 fake). The sample is stratified by label, so it keeps the real/fake ratio of the full dataset. Set `SAMPLE_SIZE = None` in the notebook to train on every article. Text is lowercased and split 60/20/20 into train (6,000), validation (2,000) and test (2,000) sets. The title and body go to the model as a sentence pair, and the body is truncated so the pair fits the 512-token limit.

**Model.** LoRA adapters are applied to the query, key and value projections of all 12 attention layers, and the classification head is trained in full. That leaves 222,722 trainable parameters out of 109.7 million.

| Setting               | Value                         |
| --------------------- | ----------------------------- |
| Base model            | `google-bert/bert-base-uncased` |
| LoRA rank (`r`)       | 4                             |
| LoRA alpha            | 32                            |
| LoRA dropout          | 0.01                          |
| Target modules        | `query`, `key`, `value`       |
| Optimizer             | AdamW, learning rate 1e-4     |
| Scheduler             | Linear decay to 0 over all training steps, no warmup |
| Batch size            | 16                            |
| Max epochs            | 5                             |
| Weight decay          | 0.01                          |
| Evaluation interval   | Every 100 steps               |
| Early stopping        | Patience of 3 evaluations on validation F1 |

The checkpoint with the best validation F1 is restored at the end of training.

## Getting started

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- [Git LFS](https://git-lfs.com/), for the 245 MB dataset


### Setup

```bash
git lfs install
git clone https://github.com/hrbn/fake-news-lora-finetune.git
cd fake-news-lora-finetune
uv sync
```

### Run the notebook

```bash
uv run jupyter notebook fake-news.ipynb
```

## Limitations

The model learns what separates the fake and real articles in WELFake. The notebook strips the most obvious source markers, but the model may still pick up source-specific style and topics as much as anything about truthfulness. It hasn't been tested on articles from other sources or time periods, and it shouldn't be used as a fact-checking tool.

## Next steps

- Analyze misclassified articles for patterns.
- Add explainability, such as token attributions, to show what drives each prediction.

## Citation

The dataset comes from:

> Pawan Kumar Verma, Prateek Agrawal, and Radu Prodan. "WELFake dataset for fake news detection in text data." *IEEE Transactions on Computational Social Systems*, 2021. doi: [10.1109/TCSS.2021.3068519](https://doi.org/10.1109/TCSS.2021.3068519). Data: [10.5281/zenodo.4561253](https://doi.org/10.5281/zenodo.4561253).
