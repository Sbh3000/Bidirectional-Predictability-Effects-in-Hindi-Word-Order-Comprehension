import pandas as pd

df = pd.read_csv('Muril_surprisal_analysis.csv')

df = df.drop('Text', axis=1)
df = df.drop('Type', axis=1)

df.to_csv('Muril_surprisal_score_only.csv', index=False)


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

df = pd.read_csv('Muril_surprisal_score_only.csv')

df['is_reference'] = df['Sentence ID'].apply(lambda x: 1 if str(x).strip().endswith('.0') else 0)
features = ['Total Surprisal (Sum)', 'Max Surprisal (Max)', 'Std Dev', 'Mean Surprisal']

def cohens_d(x, y):
    nx = len(x)
    ny = len(y)
    dof = nx + ny - 2
    return (np.mean(x) - np.mean(y)) / np.sqrt(((nx-1)*np.std(x, ddof=1) ** 2 + (ny-1)*np.std(y, ddof=1) ** 2) / dof)

print("="*80)
print(f"{'DEEP DATA ANALYSIS REPORT':^80}")
print("="*80)

print(f"\n1. DATASET OVERVIEW")
print(f"Total Samples: {len(df)}")
print(f"References:    {len(df[df['is_reference']==1])} (Target)")
print(f"Variants:      {len(df[df['is_reference']==0])} (Distractors)")
print("-" * 80)

print(f"\n2. GROUP COMPARISON (Mean ± Std Dev)")
print(f"{'Feature':<25} | {'Reference (Target)':<20} | {'Variant (Distractor)':<20} | {'Gap'}")
print("-" * 80)

ref_df = df[df['is_reference'] == 1]
var_df = df[df['is_reference'] == 0]

for col in features:
    ref_m, ref_s = ref_df[col].mean(), ref_df[col].std()
    var_m, var_s = var_df[col].mean(), var_df[col].std()
    gap = ref_m - var_m
    print(f"{col:<25} | {ref_m:.2f} ± {ref_s:.2f}        | {var_m:.2f} ± {var_s:.2f}        | {gap:+.2f}")

print(f"\n3. STATISTICAL SIGNIFICANCE (T-Test & Cohen's d)")
print("Note: P-value < 0.05 implies significant difference.")
print("      Cohen's d > 0.8 is a 'Large' effect size (very distinguishable).")
print("-" * 80)
print(f"{'Feature':<25} | {'T-Statistic':<12} | {'P-Value':<10} | {'Cohen`s d':<10} | {'Interpretation'}")

for col in features:
    t_stat, p_val = stats.ttest_ind(ref_df[col], var_df[col], equal_var=False)
    d = cohens_d(ref_df[col], var_df[col])

    if abs(d) > 0.8: strength = "Strong"
    elif abs(d) > 0.5: strength = "Medium"
    else: strength = "Weak"

    significance = "**" if p_val < 0.05 else ""

    print(f"{col:<25} | {t_stat:+.4f}      | {p_val:.4f} {significance:<3} | {d:+.4f}     | {strength}")

print(f"\n4. FEATURE REDUNDANCY (Correlation Matrix)")
print("Values close to 1.0 mean features carry the exact same information.")
print("-" * 80)
numeric_df = df[features]
print(numeric_df.corr().round(2))

print(f"\n5. OUTLIER CHECK (Z-Score > 3)")
print("Identifying sentences that are statistically 'weird' compared to the rest.")
print("-" * 80)

z_scores = np.abs(stats.zscore(df[features]))
outliers = np.where(z_scores > 3)

if len(outliers[0]) > 0:
    for i in range(len(outliers[0])):
        row_idx = outliers[0][i]
        col_idx = outliers[1][i]
        val = df.iloc[row_idx][features[col_idx]]
        sent_id = df.iloc[row_idx]['Sentence ID']
        print(f"Feature '{features[col_idx]}' in ID {sent_id} is an outlier (Value: {val:.2f})")
else:
    print("No extreme outliers detected (Z-Score > 3).")

print("="*80)


import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score, confusion_matrix

FILENAME = 'Muril_surprisal_score_only.csv'

print(f"Loading data from {FILENAME}...")
try:
    df = pd.read_csv(FILENAME)
except FileNotFoundError:
    print(f"Error: {FILENAME} not found. Please make sure the file is in the same folder.")
    exit()

print("Preprocessing data...")

df['is_reference'] = df['Sentence ID'].astype(str).apply(lambda x: 1 if x.strip().endswith('.0') else 0)

# Dropping 'Std Dev' because it is 89% correlated with Max Surprisal
X = df[['Total Surprisal (Sum)', 'Max Surprisal (Max)', 'Mean Surprisal']]
y = df['is_reference']

pos_count = y.sum()
neg_count = len(y) - pos_count
scale_pos_weight = neg_count / pos_count

print(f"Dataset Size: {len(df):,} samples")
print(f"Class Balance: {pos_count:,} References (Target) vs {neg_count:,} Variants")
print(f"Imbalance Ratio: 1 : {neg_count/pos_count:.1f}")
print("-" * 60)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=50,
        class_weight='balanced',
        max_depth=10,
        n_jobs=-1,
        random_state=42
    ),
    "Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=100,
        class_weight='balanced',
        random_state=42
    )
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    'precision': make_scorer(precision_score, zero_division=0),
    'recall':    make_scorer(recall_score, zero_division=0),
    'f1':        make_scorer(f1_score, zero_division=0)
}

print(f"{'MODEL PERFORMANCE REPORT (Target Class: Reference)':^70}")
print("=" * 70)
print(f"{'Model':<20} | {'Recall':<10} | {'Precision':<10} | {'F1-Score':<10}")
print("-" * 70)

for name, model in models.items():
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    mean_recall = scores['test_recall'].mean()
    mean_precision = scores['test_precision'].mean()
    mean_f1 = scores['test_f1'].mean()

    print(f"{name:<20} | {mean_recall:.2%}     | {mean_precision:.2%}     | {mean_f1:.4f}")

print("=" * 70)
print("\nINTERPRETATION GUIDE:")
print("1. RECALL is the most important metric here.")
print("   - It answers: 'Out of all true References, what % did we find?'")
print("   - Since References are rare (5%), missing them is expensive.")
print("2. PRECISION answers: 'When we claimed it was a Reference, how often were we right?'")
print("   - Low precision means many Variants are being falsely flagged as References.")


import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

FILENAME = 'Muril_surprisal_score_only.csv'
try:
    df = pd.read_csv(FILENAME)
except FileNotFoundError:
    print(f"Error: {FILENAME} not found.")
    exit()

print("Generating Group-Wise Features...")

df['Group_ID'] = df['Sentence ID'].astype(str).apply(lambda x: x.rsplit('.', 1)[0])

df['is_reference'] = df['Sentence ID'].astype(str).apply(lambda x: 1 if x.strip().endswith('.0') else 0)

group_stats = df.groupby('Group_ID')['Mean Surprisal'].agg(['min', 'mean', 'std']).reset_index()
group_stats.columns = ['Group_ID', 'Group_Min', 'Group_Mean', 'Group_Std']

df = pd.merge(df, group_stats, on='Group_ID', how='left')

df['Delta_From_Min'] = df['Mean Surprisal'] - df['Group_Min']

df['Group_Z_Score'] = (df['Mean Surprisal'] - df['Group_Mean']) / (df['Group_Std'] + 1e-6)

df['In_Group_Rank'] = df.groupby('Group_ID')['Mean Surprisal'].rank(ascending=True)

features = [
    'Mean Surprisal',
    'Max Surprisal (Max)',
    'Delta_From_Min',
    'Group_Z_Score',
    'In_Group_Rank'
]

X = df[features]
y = df['is_reference']
groups = df['Group_ID']

print("-" * 60)
print(f"New Feature Set:\n{X.head().to_string()}")
print("-" * 60)

cv = StratifiedGroupKFold(n_splits=5)

model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=200,
    class_weight='balanced',
    random_state=42
)

scoring = {
    'precision': make_scorer(precision_score, zero_division=0),
    'recall':    make_scorer(recall_score, zero_division=0),
    'f1':        make_scorer(f1_score, zero_division=0)
}

print("Training Advanced Model (HistGradientBoosting)...")
scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=-1)

print("\n" + "="*60)
print(f"{'FINAL PERFORMANCE REPORT':^60}")
print("="*60)
print(f"Recall:    {scores['test_recall'].mean():.2%}  (Target: >80%)")
print(f"Precision: {scores['test_precision'].mean():.2%}  (Target: Improved)")
print(f"F1-Score:  {scores['test_f1'].mean():.4f}")
print("-" * 60)

from sklearn.inspection import permutation_importance
model.fit(X, y)
result = permutation_importance(model, X, y, n_repeats=10, random_state=42, n_jobs=-1)

importances = pd.DataFrame({
    'Feature': features,
    'Importance': result.importances_mean
}).sort_values(by='Importance', ascending=False)

print("\nWhat drove the decision?")
print(importances)


import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

df = pd.read_csv('Muril_surprisal_score_only.csv')

df['Group_ID'] = df['Sentence ID'].astype(str).apply(lambda x: x.rsplit('.', 1)[0])
df['is_reference'] = df['Sentence ID'].astype(str).apply(lambda x: 1 if x.strip().endswith('.0') else 0)

group_stats = df.groupby('Group_ID')['Mean Surprisal'].agg(['min', 'mean', 'std']).reset_index()
group_stats.columns = ['Group_ID', 'Group_Min', 'Group_Mean', 'Group_Std']
df = pd.merge(df, group_stats, on='Group_ID', how='left')

df['Delta_From_Min'] = df['Mean Surprisal'] - df['Group_Min']
df['Group_Z_Score'] = (df['Mean Surprisal'] - df['Group_Mean']) / (df['Group_Std'] + 1e-6)
df['In_Group_Rank'] = df.groupby('Group_ID')['Mean Surprisal'].rank(ascending=True)

X = df[['Mean Surprisal', 'Max Surprisal (Max)', 'Delta_From_Min', 'Group_Z_Score', 'In_Group_Rank']]
y = df['is_reference']
groups = df['Group_ID']

models = {
    "Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=100, class_weight='balanced', random_state=42
    ),
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight='balanced', C=0.1, random_state=42)
    ),
    "Decision Tree (Simple)": DecisionTreeClassifier(
        max_depth=3, class_weight='balanced', random_state=42
    )
}

cv = StratifiedGroupKFold(n_splits=5)
scoring = {'precision': make_scorer(precision_score, zero_division=0),
           'recall': make_scorer(recall_score, zero_division=0),
           'f1': make_scorer(f1_score, zero_division=0)}

print(f"{'MODEL SHOWDOWN':^60}")
print("="*60)
print(f"{'Model':<22} | {'Recall':<9} | {'Precision':<9} | {'F1'}")
print("-" * 60)

for name, model in models.items():
    scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=-1)
    print(f"{name:<22} | {scores['test_recall'].mean():.1%}    | {scores['test_precision'].mean():.1%}    | {scores['test_f1'].mean():.3f}")

tree_model = models["Decision Tree (Simple)"]
tree_model.fit(X, y)
print("-" * 60)
print("Decision Tree Rules (What matters most?):")
importances = pd.Series(tree_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importances.head(3))


import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score, accuracy_score

FILENAME = 'Muril_surprisal_score_only.csv'
try:
    df = pd.read_csv(FILENAME)
except FileNotFoundError:
    print(f"Error: {FILENAME} not found.")
    exit()

print("Generating features...")

df['Group_ID'] = df['Sentence ID'].astype(str).apply(lambda x: x.rsplit('.', 1)[0])
df['is_reference'] = df['Sentence ID'].astype(str).apply(lambda x: 1 if x.strip().endswith('.0') else 0)

group_stats = df.groupby('Group_ID')['Mean Surprisal'].agg(['min', 'mean', 'std']).reset_index()
group_stats.columns = ['Group_ID', 'Group_Min', 'Group_Mean', 'Group_Std']
df = pd.merge(df, group_stats, on='Group_ID', how='left')

df['Delta_From_Min'] = df['Mean Surprisal'] - df['Group_Min']
df['Group_Z_Score'] = (df['Mean Surprisal'] - df['Group_Mean']) / (df['Group_Std'] + 1e-6)
df['In_Group_Rank'] = df.groupby('Group_ID')['Mean Surprisal'].rank(ascending=True)

X = df[['Mean Surprisal', 'Max Surprisal (Max)', 'Delta_From_Min', 'Group_Z_Score', 'In_Group_Rank']]
y = df['is_reference']
groups = df['Group_ID']

models = {
    "Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=100, class_weight='balanced', random_state=42
    ),
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight='balanced', C=0.1, random_state=42)
    ),
    "Decision Tree (Simple)": DecisionTreeClassifier(
        max_depth=3, class_weight='balanced', random_state=42
    )
}

cv = StratifiedGroupKFold(n_splits=5)

scoring = {
    'accuracy': 'accuracy',
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0),
    'f1': make_scorer(f1_score, zero_division=0)
}

print("\n" + "="*80)
print(f"{'MODEL SHOWDOWN (With Accuracy)':^80}")
print("="*80)
print(f"{'Model':<25} | {'Accuracy':<10} | {'Recall':<10} | {'Precision':<10} | {'F1'}")
print("-" * 80)

for name, model in models.items():
    scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=-1)

    print(f"{name:<25} | "
          f"{scores['test_accuracy'].mean():.2%}     | "
          f"{scores['test_recall'].mean():.2%}     | "
          f"{scores['test_precision'].mean():.2%}     | "
          f"{scores['test_f1'].mean():.3f}")

print("="*80)
print("Note: Baseline Accuracy (Guessing 'Variant' for everything) is ~95.16%")
print("      Any accuracy above 95.16% indicates the model is finding References.")


import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score

FILENAME = 'Muril_surprisal_score_only.csv'

print(f"Loading {FILENAME}...")
try:
    df = pd.read_csv(FILENAME)
except FileNotFoundError:
    print(f"Error: {FILENAME} not found.")
    exit()

df['Group_ID'] = df['Sentence ID'].astype(str).apply(lambda x: x.rsplit('.', 1)[0])
df['is_reference'] = df['Sentence ID'].astype(str).apply(lambda x: 1 if x.strip().endswith('.0') else 0)

group_stats = df.groupby('Group_ID')['Mean Surprisal'].agg(['min', 'mean', 'std']).reset_index()
group_stats.columns = ['Group_ID', 'Group_Min', 'Group_Mean', 'Group_Std']
df = pd.merge(df, group_stats, on='Group_ID', how='left')

df['Delta_From_Min'] = df['Mean Surprisal'] - df['Group_Min']
df['Group_Z_Score'] = (df['Mean Surprisal'] - df['Group_Mean']) / (df['Group_Std'] + 1e-6)
df['In_Group_Rank'] = df.groupby('Group_ID')['Mean Surprisal'].rank(ascending=True)

X = df[['Mean Surprisal', 'Max Surprisal (Max)', 'Delta_From_Min', 'Group_Z_Score', 'In_Group_Rank']]
y = df['is_reference']
groups = df['Group_ID']

print(f"Data Prepared: {len(df)} samples.")
print("-" * 80)

from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000)),
    "Ridge Classifier": make_pipeline(StandardScaler(), RidgeClassifier(class_weight='balanced')),
    "SGD Classifier": make_pipeline(StandardScaler(), SGDClassifier(class_weight='balanced', loss='hinge')),
    "Decision Tree (Depth 3)": DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=10, class_weight='balanced', n_jobs=-1, random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=100, class_weight='balanced', random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=42),
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Gaussian Naive Bayes": GaussianNB()
}

cv = StratifiedGroupKFold(n_splits=5)

scoring = {
    'f1': make_scorer(f1_score, zero_division=0),
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0)
}

print(f"{'GRAND TOURNAMENT RESULTS':^80}")
print("="*80)
print(f"{'Model Name':<25} | {'F1-Score':<8} | {'Precision':<10} | {'Recall':<10}")
print("-" * 80)

results = []

for name, model in models.items():
    scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=-1)

    f1 = scores['test_f1'].mean()
    prec = scores['test_precision'].mean()
    rec = scores['test_recall'].mean()

    results.append({'Model': name, 'F1': f1, 'Precision': prec, 'Recall': rec})

    print(f"{name:<25} | {f1:.4f}   | {prec:.2%}     | {rec:.2%}")

print("="*80)

print("\nRunning Split Validation Check (Random vs Group)...")

X_train_rnd, X_test_rnd, y_train_rnd, y_test_rnd = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
bad_model = DecisionTreeClassifier(max_depth=3, class_weight='balanced')
bad_model.fit(X_train_rnd, y_train_rnd)
bad_score = f1_score(y_test_rnd, bad_model.predict(X_test_rnd))

g_train_inds, g_test_inds = next(StratifiedGroupKFold(n_splits=5).split(X, y, groups))
X_train_grp, X_test_grp = X.iloc[g_train_inds], X.iloc[g_test_inds]
y_train_grp, y_test_grp = y.iloc[g_train_inds], y.iloc[g_test_inds]

good_model = DecisionTreeClassifier(max_depth=3, class_weight='balanced')
good_model.fit(X_train_grp, y_train_grp)
good_score = f1_score(y_test_grp, good_model.predict(X_test_grp))

print(f"Random Split F1 (Risk of Leakage): {bad_score:.4f}")
print(f"Group  Split F1 (Robust/Safe):     {good_score:.4f}")

if abs(bad_score - good_score) > 0.05:
    print(">> WARNING: Significant difference detected! Your model relies on Group Context.")
else:
    print(">> Variation check passed. Model generalizes well.")


import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score

try:
    df = pd.read_csv('Muril_surprisal_score_only.csv')
except FileNotFoundError:
    print("File not found.")
    exit()

df['Group_ID'] = df['Sentence ID'].astype(str).apply(lambda x: x.rsplit('.', 1)[0])
df['is_reference'] = df['Sentence ID'].astype(str).apply(lambda x: 1 if x.strip().endswith('.0') else 0)

group_stats = df.groupby('Group_ID')['Mean Surprisal'].agg(['min', 'mean', 'std']).reset_index()
group_stats.columns = ['Group_ID', 'Group_Min', 'Group_Mean', 'Group_Std']
df = pd.merge(df, group_stats, on='Group_ID', how='left')

df['Delta_From_Min'] = df['Mean Surprisal'] - df['Group_Min']
df['Group_Z_Score'] = (df['Mean Surprisal'] - df['Group_Mean']) / (df['Group_Std'] + 1e-6)
df['In_Group_Rank'] = df.groupby('Group_ID')['Mean Surprisal'].rank(ascending=True)

X = df[['Mean Surprisal', 'Max Surprisal (Max)', 'Delta_From_Min', 'Group_Z_Score', 'In_Group_Rank']]
y = df['is_reference']
groups = df['Group_ID']

models = {
    "Decision Tree (Simple)": DecisionTreeClassifier(
        max_depth=3, class_weight='balanced', random_state=42
    ),
    "Neural Network (MLP)": make_pipeline(
        MinMaxScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            max_iter=500,
            random_state=42
        )
    ),
    "Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=100, class_weight='balanced', random_state=42
    )
}

cv = StratifiedGroupKFold(n_splits=5)
scoring = {
    'accuracy': 'accuracy',
    'f1': make_scorer(f1_score, zero_division=0),
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0)
}

print(f"{'NEURAL NETWORK vs DECISION TREE':^85}")
print("="*85)
print(f"{'Model':<25} | {'Recall (Found)':<15} | {'Precision (Right)':<18} | {'F1-Score':<10}")
print("-" * 85)

for name, model in models.items():
    scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=-1)

    print(f"{name:<25} | "
          f"{scores['test_recall'].mean():.2%}          | "
          f"{scores['test_precision'].mean():.2%}             | "
          f"{scores['test_f1'].mean():.4f}")

print("="*85)


import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score

try:
    df = pd.read_csv('Muril_surprisal_score_only.csv')
except FileNotFoundError:
    print("File not found.")
    exit()

df['Group_ID'] = df['Sentence ID'].astype(str).apply(lambda x: x.rsplit('.', 1)[0])
df['is_reference'] = df['Sentence ID'].astype(str).apply(lambda x: 1 if x.strip().endswith('.0') else 0)

group_stats = df.groupby('Group_ID')['Mean Surprisal'].agg(['min', 'mean', 'std']).reset_index()
group_stats.columns = ['Group_ID', 'Group_Min', 'Group_Mean', 'Group_Std']
df = pd.merge(df, group_stats, on='Group_ID', how='left')

df['Delta_From_Min'] = df['Mean Surprisal'] - df['Group_Min']
df['Group_Z_Score'] = (df['Mean Surprisal'] - df['Group_Mean']) / (df['Group_Std'] + 1e-6)
df['In_Group_Rank'] = df.groupby('Group_ID')['Mean Surprisal'].rank(ascending=True)

X = df[['Mean Surprisal', 'Max Surprisal (Max)', 'Delta_From_Min', 'Group_Z_Score', 'In_Group_Rank']]
y = df['is_reference']
groups = df['Group_ID']

model_tree = DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=42)
model_boost = HistGradientBoostingClassifier(max_iter=100, class_weight='balanced', random_state=42)
model_nn = make_pipeline(
    MinMaxScaler(),
    MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', alpha=0.0001, max_iter=500, random_state=42)
)

ensembles = {
    "Neural Network (Single)": model_nn,
    "Voting Ensemble (Soft)": VotingClassifier(
        estimators=[('tree', model_tree), ('nn', model_nn), ('boost', model_boost)],
        voting='soft', n_jobs=-1
    ),
    "Stacking (Manager)": StackingClassifier(
        estimators=[('tree', model_tree), ('nn', model_nn), ('boost', model_boost)],
        final_estimator=LogisticRegression(class_weight='balanced'),
        cv=5, n_jobs=-1
    )
}

cv = StratifiedGroupKFold(n_splits=5)

scoring = {
    'accuracy': 'accuracy',
    'f1': make_scorer(f1_score, zero_division=0),
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0)
}

print(f"{'ENSEMBLE ACCURACY REPORT':^100}")
print("="*100)
print(f"{'Model':<25} | {'Accuracy':<10} | {'Recall':<10} | {'Precision':<10} | {'F1'}")
print("-" * 100)

for name, model in ensembles.items():
    scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=-1)

    print(f"{name:<25} | "
          f"{scores['test_accuracy'].mean():.2%}     | "
          f"{scores['test_recall'].mean():.2%}     | "
          f"{scores['test_precision'].mean():.2%}     | "
          f"{scores['test_f1'].mean():.4f}")

print("="*100)
print("Baseline Accuracy (Zero Rule): ~95.16%")
