import pandas as pd
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB


def run_experiment(file_path, dataset_name):

    print(f"\nLoading {dataset_name} dataset...")
    df = pd.read_csv(file_path)

    print(f"Loaded {len(df)} rows.")

    X = df[["Total Surprisal (Sum)"]]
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
    print(f"{dataset_name:^85}")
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


run_experiment("GPT_joachims_transformed.csv", "GPT FEATURES (Total Surprisal Only)")
run_experiment("Muril_joachims_transformed.csv", "MuRIL FEATURES (Total Surprisal Only)")


import pandas as pd
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB

feature_experiments = {
    "1. Peak Difficulty": [
        "Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"
    ],
    "2. Global Load": [
        "Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"
    ],
    "3. Variance": [
        "Std Dev", "Max_Adj_Sum", "Max_Norm_Score"
    ],
    "4. Orthogonal Champions": [
        "Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"
    ],
    "5. Baseline (All Surprisal Features)": [
        "Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
        "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
        "Max_Adj_Sum", "Max_Norm_Score"
    ]
}


def run_grouped_experiments(file_path, dataset_name):

    print(f"\n{'-'*90}")
    print(f"LOADING DATASET: {dataset_name}")
    print(f"{'-'*90}")

    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded {len(df)} rows.\n")
    except FileNotFoundError:
        print(f"Error: Could not find {file_path}. Skipping.\n")
        return

    y = df["Label"]
    groups = df["Group_ID"]

    gkf = GroupKFold(n_splits=5)

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Ridge Classifier": make_pipeline(StandardScaler(), RidgeClassifier()),
        "Decision Tree": DecisionTreeClassifier(max_depth=15, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=200, random_state=42),
        "GaussianNB": make_pipeline(StandardScaler(), GaussianNB())
    }

    results = []

    for exp_name, features in feature_experiments.items():

        print("="*90)
        print(f" EXPERIMENT: {exp_name} ".center(90, '='))
        print("="*90)
        print(f"Features: {', '.join(features)}")
        print("-" * 90)
        print(f"{'Model Name':<25} | {'F1':<8} | {'Accuracy':<9} | {'Precision':<9} | {'Recall':<9}")
        print("-" * 90)

        valid_features = [f for f in features if f in df.columns]

        if not valid_features:
            print(f"None of the features for '{exp_name}' were found. Skipping...\n")
            continue

        X = df[valid_features]

        for name, model in models.items():

            scores = cross_validate(
                model, X, y, groups=groups, cv=gkf,
                scoring=["f1", "accuracy", "precision", "recall"],
                n_jobs=-1
            )

            f1 = scores['test_f1'].mean()
            acc = scores['test_accuracy'].mean()
            prec = scores['test_precision'].mean()
            rec = scores['test_recall'].mean()

            print(f"{name:<25} | {f1:.4f}   | {acc:.4f}    | {prec:.4f}    | {rec:.4f}")

            results.append({
                "Dataset": dataset_name,
                "Experiment": exp_name,
                "Features": ", ".join(valid_features),
                "Model": name,
                "F1": f1,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec
            })

        print("\n")

    results_df = pd.DataFrame(results)

    output_file = f"{dataset_name.replace(' ', '_')}_experiment_results.csv"
    results_df.to_csv(output_file, index=False)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    run_grouped_experiments("GPT_joachims_transformed.csv", "GPT DATASET")
    run_grouped_experiments("Muril_joachims_transformed.csv", "MuRIL DATASET")
