"""Modal job: train TabPFN-2 on MILUV "random 1" CIR, test on MILUV "static" CIR.

Run with:
    modal run scripts/exp_2026_jun/train_random1_test_static_tabpfn_modal.py
"""

import modal

app = modal.App("miluv-tabpfn-random1-to-static")

RANDOM1_DIR = "data/source_data/miluv/cirObstacles_1_random3_0/ifo001"
STATIC_DIR = "data/source_data/miluv/cirObstaclesOneTag_1_static_0/ifo001"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("pandas", "numpy", "scikit-learn", "tabpfn", "rich")
    .add_local_dir(RANDOM1_DIR, remote_path=f"/data/{RANDOM1_DIR}")
    .add_local_dir(STATIC_DIR, remote_path=f"/data/{STATIC_DIR}")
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

    uwb_constellation_pos = {
        0: {
            0: [3.273827392578125, 3.46404736328125, 1.8093309326171875],
            1: [3.186386962890625, 0.27394485473632812, 1.5884853515625],
            2: [2.850500244140625, -2.923056884765625, 1.89742041015625],
            3: [-2.497634521484375, -3.5018203125, 1.7730911865234375],
            4: [-2.95793310546875, 0.6128419189453125, 1.65714208984375],
            5: [-2.734676513671875, 3.65854248046875, 1.890254638671875],
        }
    }

    def is_nlos_miluv(tag_id) -> int:
        return 1 if tag_id in [1, 3, 4] else 0

    def get_dist_for_row(drone_x, drone_y, drone_z, anchor_id):
        if anchor_id not in uwb_constellation_pos[0]:
            return np.nan
        anchor_pos = uwb_constellation_pos[0][anchor_id]
        return np.sqrt(
            (anchor_pos[0] - drone_x) ** 2
            + (anchor_pos[1] - drone_y) ** 2
            + (anchor_pos[2] - drone_z) ** 2
        )

    def get_gt_dist_drone_to_anchor(cir_df, mocap_df) -> pd.DataFrame:
        merged = pd.merge_asof(cir_df, mocap_df, on="timestamp", direction="nearest")
        merged["gt_distance_mocap"] = merged.apply(
            lambda row: get_dist_for_row(
                row["pose.position.x"],
                row["pose.position.y"],
                row["pose.position.z"],
                row["to_id"],
            ),
            axis=1,
        )
        merged.dropna(subset=["gt_distance_mocap"], inplace=True)
        return merged

    def load_miluv_cir(source_dir: str):
        cir_df = pd.read_csv(f"{source_dir}/uwb_cir.csv")
        range_df = pd.read_csv(f"{source_dir}/uwb_range.csv")
        mocap_df = pd.read_csv(f"{source_dir}/mocap.csv")

        cir_and_mocap_df = get_gt_dist_drone_to_anchor(cir_df, mocap_df)
        df = pd.merge_asof(
            cir_and_mocap_df,
            range_df[["range", "gt_range", "timestamp", "from_id", "to_id"]],
            on="timestamp",
            direction="nearest",
            by=["from_id", "to_id"],
        ).dropna()

        X = np.array([eval(x) for x in df["cir"].values]).astype(np.float64)
        y = df["to_id"].apply(is_nlos_miluv).values
        return X, y

    X_train, y_train = load_miluv_cir(f"/data/{RANDOM1_DIR}")
    X_test, y_test = load_miluv_cir(f"/data/{STATIC_DIR}")

    rprint(f"Train (miluv random-1): X={X_train.shape}, LOS={np.sum(y_train == 0)}, NLOS={np.sum(y_train == 1)}")
    rprint(f"Test  (miluv static):   X={X_test.shape}, LOS={np.sum(y_test == 0)}, NLOS={np.sum(y_test == 1)}")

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
