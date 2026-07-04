from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from joblib import dump
import json
import os
import numpy as np

def main():
    #load dataset
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = list(data.feature_names)
    target_names = list(data.target_names)

    print(f"Dataset: {data.DESCR.splitlines()[0]}")
    print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"Classes: {target_names}")
    print(f"Class distribution: malignant={sum(y == 0)}, benign={sum(y == 1)}")
    print("-" * 50)

    #split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    #train models
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        }

    #print comparison
    print(f"\n{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print("=" * 73)
    for name, metrics in results.items():
        print(
            f"{name:<25} {metrics['accuracy']:<12.4f} {metrics['precision']:<12.4f}"
            f"{metrics['recall']:<12.4f} {metrics['f1']:<12.4f}"
        )

    # Select best model by F1 score
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = results[best_name]["model"]
    best_metrics = results[best_name]

    print(f"\nBest model: {best_name} (F1: {best_metrics['f1']:.4f})")

    # Save model and artifacts
    os.makedirs("models", exist_ok=True)
    dump(best_model, "models/model.joblib")
    dump(feature_names, "models/feature_names.joblib")

    # Save metadata with feature importances
    importances = best_model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:5]
    top_features = [
        {"name": feature_names[i], "importance": float(importances[i])}
        for i in top_indices
    ]

    metadata = {
        "model_type": best_name,
        "accuracy": best_metrics["accuracy"],
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1_score": best_metrics["f1"],
        "n_features": len(feature_names),
        "target_names": target_names,
        "feature_names": feature_names,
        "top_features": top_features,
    }
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Model saved to models/model.joblib")
    print(f"Metadata saved to models/metadata.json")


if __name__ == "__main__":
    main()