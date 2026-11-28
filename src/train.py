import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.data_validation import validate_dataframe


def load_config(path: str = "config/params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    df_raw = pd.read_csv(config["data"]["raw_path"])
    df = validate_dataframe(df_raw)

    target = config["data"]["target_col"]
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y
    )

    with mlflow.start_run() as run:
        params = {
            "n_estimators": config["model"]["n_estimators"],
            "max_depth": config["model"]["max_depth"],
            "random_state": config["data"]["random_state"]
        }
        mlflow.log_params(params)

        clf = RandomForestClassifier(**params)
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        metrics = {
            "f1_score": float(f1_score(y_test, preds, zero_division=0)),
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0))
        }
        mlflow.log_metrics(metrics)

        os.makedirs("artifacts", exist_ok=True)
        model_path = "artifacts/model.joblib"
        joblib.dump(clf, model_path)
        mlflow.log_artifact(model_path, artifact_path="model_binary")
        mlflow.sklearn.log_model(
            sk_model=clf,
            name="model",
            registered_model_name=config["mlflow"]["registered_model_name"],
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        with open("artifacts/metrics.yaml", "w") as f:
            yaml.safe_dump(metrics, f)

        print(f"Run ID: {run.info.run_id} | Métricas: {metrics}")

if __name__ == "__main__":
    main()
