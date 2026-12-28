# classification project - predicting the difficulty of a MoonBoard bouldering problem
# from the holds it uses. each hold on the board is a feature (bag of words, but holds).
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB

os.makedirs('figures', exist_ok=True)

# the MoonBoard 2016 grid: 11 columns A-K, 18 rows. a hold is written like "K18"
COLS = 'ABCDEFGHIJK'
ROWS = 18
GRADES = ['6B+', '6C', '6C+', '7A', '7A+', '7B', '7B+', '7C', '7C+', '8A', '8A+', '8B', '8B+']
buckets = ['easy', 'medium', 'hard']

# 1. load
problems = list(json.load(open('data/moonboard_problems_2016.json', encoding='utf-8')).values())
print('problems:', len(problems))
print('board:', problems[0]['Holdsetup']['Description'], '| method:', problems[0]['Method'])
print()

# 2. explore
grade_counts = pd.Series([p['Grade'] for p in problems]).value_counts().reindex(GRADES)
print('problems per grade:')
print(grade_counts)
moves = pd.Series([len(p['Moves']) for p in problems])
print('holds per problem: min', moves.min(), 'max', moves.max(), 'mean', round(moves.mean(), 1))
print('benchmark problems:', sum(p['IsBenchmark'] for p in problems))
print()

# 3. feature extraction - bag of words over holds.
# every problem becomes a binary vector of length 11*18=198, a 1 for each hold it uses
def to_vector(moves_list):
    v = np.zeros(len(COLS) * ROWS)
    for m in moves_list:
        col = COLS.find(m['Description'][0])
        row = int(m['Description'][1:]) - 1
        if 0 <= col < len(COLS) and 0 <= row < ROWS:
            v[row * len(COLS) + col] = 1
    return v

X = np.array([to_vector(p['Moves']) for p in problems])
print('feature matrix:', X.shape, '(one column per hold on the board)')

# the label: bucket the 13 grades into easy / medium / hard
def bucket(grade):
    i = GRADES.index(grade)
    return 'easy' if i <= 2 else 'medium' if i <= 6 else 'hard'

y = np.array([bucket(p['Grade']) for p in problems])
print('label distribution:', pd.Series(y).value_counts().reindex(buckets).to_dict())
most_common = pd.Series(y).value_counts().idxmax()
print('always answering', most_common, 'gives:', round((y == most_common).mean(), 3))
print()

# a heatmap of how often each hold is used, just to see the board
usage = X.mean(axis=0).reshape(ROWS, len(COLS))
plt.figure(figsize=(4, 6))
plt.imshow(usage, cmap='hot', origin='lower')
plt.colorbar(label='share of problems using the hold')
plt.xticks(range(len(COLS)), list(COLS)); plt.yticks(range(0, ROWS, 2), range(1, ROWS + 1, 2))
plt.title('How often every hold is used'); plt.xlabel('Column'); plt.ylabel('Row')
plt.tight_layout(); plt.savefig('figures/hold_usage.png', dpi=150); plt.close()

grade_counts.plot(kind='bar', figsize=(7, 4), color='steelblue')
plt.title('Number of problems per grade'); plt.xlabel('Grade'); plt.ylabel('Problems')
plt.tight_layout(); plt.savefig('figures/grade_distribution.png', dpi=150); plt.close()
print('saved the plots in the figures folder')
print()

# 5. split - stratify keeps the same share of easy/medium/hard in both sets.
# no scaling here: the features are already binary (0/1), so StandardScaler is not needed
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print('train:', len(X_train), ' test:', len(X_test))
print()

# 4+6. train the three models from the course + a most-frequent baseline.
# BernoulliNB is the naive bayes that fits binary (word-presence) features
models = [('Baseline (most frequent)', DummyClassifier(strategy='most_frequent')),
          ('Logistic Regression', LogisticRegression(max_iter=1000)),
          ('Naive Bayes (Bernoulli)', BernoulliNB()),
          ('Perceptron', Perceptron(random_state=42))]
for name, model in models:
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print('==========', name, '==========')
    print('accuracy:', round(accuracy_score(y_test, predictions), 3))
    # 3 classes, so precision/recall come out per class and then averaged (macro)
    print(classification_report(y_test, predictions, labels=buckets, digits=3, zero_division=0))

# 7. Logistic Regression was best, look closer
best = models[1][1]
predictions = best.predict(X_test)
matrix = confusion_matrix(y_test, predictions, labels=buckets)
print('confusion matrix (rows = real, columns = predicted):')
print(pd.DataFrame(matrix, index=buckets, columns=buckets))
print()

plt.figure(figsize=(5, 4.5))
plt.imshow(matrix, cmap='Blues')
plt.xticks(range(3), buckets); plt.yticks(range(3), buckets)
plt.xlabel('Predicted'); plt.ylabel('Real'); plt.title('Confusion matrix - Logistic Regression')
for i in range(3):
    for j in range(3):
        plt.text(j, i, matrix[i, j], ha='center', va='center',
                 color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
plt.tight_layout(); plt.savefig('figures/confusion_matrix.png', dpi=150); plt.close()

# check it is not just a lucky split
scores = cross_val_score(best, X_train, y_train, cv=5)
print('5 fold cross validation:', scores.round(3), ' average:', round(scores.mean(), 3))
