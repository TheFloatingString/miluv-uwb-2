"""Modal job: train TabPFN-2 on Husky (range, fpp1, fpp2), test on MILUV "random 1" (range, fpp1, fpp2).

Run with:
    modal run scripts/exp_2026_jun/train_husky_test_random1_range_fpp_tabpfn_modal.py
"""

import modal

app = modal.App("miluv-tabpfn-husky-to-random1-range-fpp")

RANDOM1_CSV = "data/source_data/miluv/cirObstacles_1_random3_0/ifo001/uwb_range.csv"
RANDOM1_NLOS_TO_IDS = [1, 3, 4]

HUSKY_DIR = "data/source_data/husky"
HUSKY_CSV = "calibrated_uwb_nlos_0_1_4.csv"
HUSKY_NLOS_TO_IDS = [0, 1, 4]

FEATURE_COLS = ["range", "fpp1", "fpp2", "bias"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("pandas", "numpy", "scikit-learn", "tabpfn", "rich")
    .add_local_file(RANDOM1_CSV, remote_path=f"/data/{RANDOM1_CSV}")
    .add_local_file(f"{HUSKY_DIR}/{HUSKY_CSV}", remote_path=f"/data/{HUSKY_DIR}/{HUSKY_CSV}")
)


@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    secrets=[modal.Secret.from_name("tabpfn-token")],
)
def run_experiment() -> dict:
    import numpy as np
    import pandas as pd
    from rich import print as rprint
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from tabpfn import TabPFNClassifier

    def load_husky():
        df = pd.read_csv(f"/data/{HUSKY_DIR}/{HUSKY_CSV}")
        y = df["to_id"].isin(HUSKY_NLOS_TO_IDS).astype(int).values
        X = df[FEATURE_COLS].values.astype(np.float64)
        return X, y

    def load_random1():
        df = pd.read_csv(f"/data/{RANDOM1_CSV}")
        y = df["to_id"].isin(RANDOM1_NLOS_TO_IDS).astype(int).values
        X = df[FEATURE_COLS].values.astype(np.float64)
        return X, y

    X_train, y_train = load_husky()
    X_test, y_test = load_random1()

    rprint(f"Train (husky {HUSKY_CSV}): X={X_train.shape}, LOS={np.sum(y_train == 0)}, NLOS={np.sum(y_train == 1)}")
    rprint(f"Test  (miluv random-1): X={X_test.shape}, LOS={np.sum(y_test == 0)}, NLOS={np.sum(y_test == 1)}")

    clf = TabPFNClassifier()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    acc_stderr = np.std(y_pred == y_test) / np.sqrt(len(y_pred))
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    rprint(f"Accuracy: {round(acc, 3)} +/- {round(acc_stderr, 3)}")
    rprint(f"F1 Score: {round(f1, 3)}")
    rprint(f"Confusion matrix (rows=true, cols=pred, [LOS, NLOS]):\n{cm}")

    return {
        "accuracy": acc,
        "accuracy_stderr": acc_stderr,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "X_train_shape": list(X_train.shape),
        "X_test_shape": list(X_test.shape),
    }


@app.local_entrypoint()
def main():
    results = run_experiment.remote()
    print(results)
