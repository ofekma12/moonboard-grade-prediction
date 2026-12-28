# MoonBoard grade prediction

Predicting how hard a climbing problem is from the holds it uses, trained on **25,907 problems** from the MoonBoard 2016 training board. Written in Python with scikit-learn for an introductory AI course at Afeka College.

![Where problems use holds, and how often](figures/hold_usage.png)

## The idea

A MoonBoard is a standard wall: 11 columns by 18 rows, with the same holds everywhere in the world. A problem is just a list of holds, so I treated it like a document made of words. Each problem becomes a binary vector of 198 features, one per hold position (Bag of Words, but for holds).

The 13 grades are grouped into three classes: easy (6B+ to 6C+), medium (7A to 7B+) and hard (7C and up).

## Results

Test set of 5,182 problems (20%, stratified):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline (always "easy") | 57.3% | 0.243 |
| Perceptron | 66.2% | 0.475 |
| Naive Bayes (Bernoulli) | 67.1% | 0.556 |
| **Logistic Regression** | **72.0%** | **0.578** |

5-fold cross-validation of the logistic regression averages 72.5%, so the split was not a lucky one.

![Confusion matrix](figures/confusion_matrix.png)

**Where it fails:** only 7.6% of the problems are hard, and the model finds just 19% of them. Most of the misses are predicted as medium. Easy and hard are rarely confused with each other.

### Going further (`advanced.py`)

- **Exact grade, 13 classes:** 38.2% accuracy, and 61.1% within one grade.
- **What makes a problem hard:** the model's weights point at the finish holds near the edges of the board. The average distance of the finish hold from the middle column grows from 2.13 (easy) to 2.59 (medium) to 2.92 (hard).

![Holds with the highest weight towards a hard problem](figures/hard_holds.png)

## Run it

```bash
pip install -r requirements.txt
python download_data.py   # about 42 MB
python main.py
python advanced.py
```

All splits use `random_state=42`, so you should get the numbers above.

## Possible next steps

The features ignore the order of the holds and the distance between them, which is a large part of what makes a climb hard. Adding move distances and hold types could help, as could class weights or oversampling for recall on hard problems.

## Data

The problems come from [e-sr/moonboard](https://github.com/e-sr/moonboard). The data is downloaded from there and is not included in this repository.
