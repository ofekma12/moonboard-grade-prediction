# advanced idea - two things on top of main.py:
# (1) predicting the exact grade (13 classes) instead of 3 buckets, to see how much
#     harder fine grained classification is
# (2) reading the weights of the model to find which holds make a problem hard
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

os.makedirs('figures', exist_ok=True)
COLS = 'ABCDEFGHIJK'
ROWS = 18
GRADES = ['6B+', '6C', '6C+', '7A', '7A+', '7B', '7B+', '7C', '7C+', '8A', '8A+', '8B', '8B+']

problems = list(json.load(open('data/moonboard_problems_2016.json', encoding='utf-8')).values())

def to_vector(moves_list):
    v = np.zeros(len(COLS) * ROWS)
    for m in moves_list:
        col = COLS.find(m['Description'][0])
        row = int(m['Description'][1:]) - 1
        if 0 <= col < len(COLS) and 0 <= row < ROWS:
            v[row * len(COLS) + col] = 1
    return v

X = np.array([to_vector(p['Moves']) for p in problems])
y = np.array([p['Grade'] for p in problems])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# (1) exact grade - 13 classes now
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print('exact grade accuracy (13 classes):', round(accuracy_score(y_test, predictions), 3))

# a wrong answer one grade away is almost right, so we also measure "within one grade"
rank = {g: i for i, g in enumerate(GRADES)}
off = np.abs([rank[p] for p in predictions] - np.array([rank[t] for t in y_test]))
print('within one grade:', round((off <= 1).mean(), 3))
print('so predicting the exact grade is much harder than the 3 buckets, as expected')
print()

# (2) which holds make a problem hard.
# we train one-vs-rest for the hardest grades and read the weight vector - a hold with a
# large positive weight pushes the model towards "hard" (it is like the normal vector of
# the decision boundary from the logistic regression tutorial)
hard = np.isin(y, ['7C', '7C+', '8A', '8A+', '8B', '8B+']).astype(int)
Xh_train, Xh_test, yh_train, yh_test = train_test_split(X, hard, test_size=0.2, random_state=42, stratify=hard)
hard_model = LogisticRegression(max_iter=1000, class_weight='balanced')
hard_model.fit(Xh_train, yh_train)

weights = hard_model.coef_[0]
holds = [f'{COLS[i % len(COLS)]}{i // len(COLS) + 1}' for i in range(len(weights))]
top = pd.Series(weights, index=holds).sort_values(ascending=False)
print('holds that most push a problem towards HARD:')
print(top.head(8))
print()
print('holds that most push a problem towards EASY:')
print(top.tail(8))
print()

# all the top holds are in row 18, but before concluding "hard problems finish high"
# we have to check whether row 18 is special at all
uses_top_row = [any(int(m['Description'][1:]) == ROWS for m in p['Moves']) for p in problems]
print('problems that finish in row 18:', sum(uses_top_row), 'of', len(problems))
print('so the height of the finish is not what separates them - every problem finishes there.')

# what really changes is WHICH finish hold. we measure how far it is from the middle
# column (F), to see if hard problems finish closer to the edges of the board
middle = COLS.find('F')
finish_offset, bucket = [], []
for p in problems:
    ends = [m['Description'] for m in p['Moves'] if m['IsEnd']]
    if not ends:
        continue
    finish_offset.append(abs(COLS.find(ends[0][0]) - middle))
    i = GRADES.index(p['Grade'])
    bucket.append('easy' if i <= 2 else 'medium' if i <= 6 else 'hard')
offsets = pd.DataFrame({'bucket': bucket, 'distance from column F': finish_offset})
print()
print('how far the finish hold is from the middle of the board:')
print(offsets.groupby('bucket')['distance from column F'].mean().reindex(['easy', 'medium', 'hard']).round(2))

plt.figure(figsize=(7, 4))
top.head(10).plot(kind='bar', color='firebrick')
plt.title('Holds with the highest weight towards a hard problem')
plt.ylabel('Weight'); plt.xlabel('Hold')
plt.tight_layout(); plt.savefig('figures/hard_holds.png', dpi=150); plt.close()
print('saved the hold-weight plot in the figures folder')
