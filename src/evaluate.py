import sys

import yaml


def check_quality_gate():
    with open("config/params.yaml", "r") as f:
        config = yaml.safe_load(f)
    with open("artifacts/metrics.yaml", "r") as f:
        metrics = yaml.safe_load(f)

    threshold = config["model"]["min_f1_threshold"]
    current_f1 = metrics["f1_score"]

    print(f"Evaluando Quality Gate: F1 actual = {current_f1:.4f} vs Umbral = {threshold:.4f}")
    if current_f1 < threshold:
        print("FALLO: El modelo no alcanza el umbral mínimo. Despliegue abortado.")
        sys.exit(1)

    print("ÉXITO: El modelo cumple con los criterios de calidad para producción.")

if __name__ == "__main__":
    check_quality_gate()
