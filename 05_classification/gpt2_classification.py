import pandas as pd
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB


df = pd.read_csv("joachims_transformed.csv")

print(f"Loaded {len(df)} rows.")


metadata_cols = ["Group_ID", "Ref_ID", "Var_ID", "Label"]

feature_cols = [c for c in df.columns if c not in metadata_cols]

X = df[feature_cols]
y = df["Label"]
groups = df["Group_ID"]


gkf = GroupKFold(n_splits=5)


models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    ),

    "Ridge Classifier": make_pipeline(
        StandardScaler(),
        RidgeClassifier()
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=15,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        n_jobs=-1,
        random_state=42
    ),

    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=200,
        random_state=42
    ),

    "GaussianNB": make_pipeline(
        StandardScaler(),
        GaussianNB()
    )
}


print("\n" + "="*85)
print(f"{'MODEL PERFORMANCE (GroupKFold)':^85}")
print("="*85)
print(f"{'Model Name':<25} | {'F1':<8} | {'Accuracy':<9} | {'Precision':<9} | {'Recall':<9}")
print("-"*85)

for name, model in models.items():
    scores = cross_validate(
        model,
        X,
        y,
        groups=groups,
        cv=gkf,
        scoring=["f1", "accuracy", "precision", "recall"],
        n_jobs=-1
    )

    print(f"{name:<25} | "
          f"{scores['test_f1'].mean():.4f} | "
          f"{scores['test_accuracy'].mean():.4f} | "
          f"{scores['test_precision'].mean():.4f} | "
          f"{scores['test_recall'].mean():.4f}")

print("="*85)


from sklearn.neural_network import MLPClassifier

nn_model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        batch_size=1024,
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        random_state=42
    )
)

print("\n" + "="*85)
print(f"{'NEURAL NETWORK RESULT':^85}")
print("="*85)
print(f"{'Model Name':<25} | {'F1-Score':<10} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10}")
print("-" * 85)

try:
    scores = cross_validate(nn_model, X, y, groups=groups, cv=gkf,
                            scoring=['f1', 'accuracy', 'precision', 'recall'],
                            n_jobs=-1)

    f1 = scores['test_f1'].mean()
    acc = scores['test_accuracy'].mean()
    prec = scores['test_precision'].mean()
    rec = scores['test_recall'].mean()

    print(f"{'Neural Network (MLP)':<25} | {f1:.4f}     | {acc:.2%}     | {prec:.2%}     | {rec:.2%}")

except Exception as e:
    print(f"Neural Network Failed: {e}")

print("="*85)
