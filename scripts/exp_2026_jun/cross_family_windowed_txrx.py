"""Train on one robot family (miluv/husky), test on the other, using the
windowed TX/RX-diff feature set from src/miluv_uwb_2/dataloader.py: 6 pairwise
tx/rx diffs, aggregated as mean+std over windows of `window_size` consecutive
per-tag measurements.

Also compares against a "standardized" feature set derived from an
investigation of the raw tx*_raw/rx*_raw columns (DW1000/DW3000 DS-TWR
timestamps, per DECAR's swapped-final-message convention, arXiv:2210.05888):
- tx1/rx2 sit on the initiator's own clock as full-resolution, un-wrapped
  hardware counter values (grow ~unbounded within a session).
- rx1/tx2/tx3 sit on the responder's own clock but are truncated to a 26-bit
  register (wrap every 2**26 ticks, ~1.05 ms) -- confirmed empirically: their
  raw diffs (tx2-rx1, tx3-tx2) go implausibly negative in ~0.3-3% of rows,
  and adding 2**26 back in those cases collapses the mean/std to match the
  clean, always-positive round1=rx2-tx1 diff almost exactly, consistently
  across every miluv AND husky dataset tested.
- rx3_raw is NOT standardizable this way: rx3-rx2 is a rock-solid constant
  (~1.539e6 ticks, std of ~3 ticks) in every miluv dataset, but is garbage in
  husky (negative in ~99.7% of rows, magnitude ~1e11) -- husky's rx3_raw
  appears to come from a different logging/calibration pipeline than
  miluv's despite the identical column name, so it is dropped entirely from
  the standardized feature set.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from miluv_uwb_2.dataloader import UwbDataset

HUSKY_DATASETS = ["husky_uwb_los_all", "husky_uwb_nlos_all_nonsevere"]
MILUV_DATASETS = [
    "miluv_cirObstacles_1_random3_0",
    "miluv_cirObstacles_3_random_0",
    "miluv_cirObstaclesOneTag_1_static_0",
]

DIFF_LABELS = ["tx1-tx2", "tx1-tx3", "tx2-tx3", "rx1-rx2", "rx1-rx3", "rx2-rx3"]
FEATURE_LABELS = [f"{f}_mean" for f in DIFF_LABELS] + [f"{f}_std" for f in DIFF_LABELS]

# DW1000/DW3000 tick period: 1 / (499.2 MHz chipping rate * 128) seconds.
TICK_NS = 1e9 / (499.2e6 * 128)
RESPONDER_CLOCK_WRAP = 2**26  # 26-bit truncated responder-clock counter

STD_DIFF_LABELS = ["round1(rx2-tx1)", "reply1(tx2-rx1)", "reply2(tx3-tx2)"]
STD_FEATURE_LABELS = [f"{f}_mean" for f in STD_DIFF_LABELS] + [f"{f}_std" for f in STD_DIFF_LABELS]

STD_PLUS_DIFF_LABELS = STD_DIFF_LABELS + ["fpp1", "fpp2", "skew1", "skew2"]
STD_PLUS_FEATURE_LABELS = [f"{f}_mean" for f in STD_PLUS_DIFF_LABELS] + [f"{f}_std" for f in STD_PLUS_DIFF_LABELS]

STD_FULL_DIFF_LABELS = STD_PLUS_DIFF_LABELS + ["range", "bias"]
STD_FULL_FEATURE_LABELS = [f"{f}_mean" for f in STD_FULL_DIFF_LABELS] + [f"{f}_std" for f in STD_FULL_DIFF_LABELS]

STD_RELSKEW_DIFF_LABELS = STD_DIFF_LABELS + ["fpp1", "fpp2", "skew1-skew2"]
STD_RELSKEW_FEATURE_LABELS = [f"{f}_mean" for f in STD_RELSKEW_DIFF_LABELS] + [f"{f}_std" for f in STD_RELSKEW_DIFF_LABELS]


def _make_windows_tagged(X: np.ndarray, y: np.ndarray, row_ids: np.ndarray, unique_ids, window_size: int) -> tuple:
    """Like _make_windows, but also returns the to_id each window came from,
    so windows can be grouped by tag for leakage-free per-tag holdout."""
    X_wins, y_wins, tag_wins = [], [], []
    for tid in unique_ids:
        mask = row_ids == tid
        Xt, yt = X[mask], y[mask]
        for i in range(0, len(Xt) - window_size + 1, window_size):
            window = Xt[i:i + window_size]
            X_wins.append(np.concatenate([np.mean(window, axis=0), np.std(window, axis=0)]))
            y_wins.append(yt[i + window_size - 1])
            tag_wins.append(tid)
    return np.array(X_wins), np.array(y_wins).ravel(), np.array(tag_wins)


def _make_windows_by_link(X: np.ndarray, y: np.ndarray, from_ids: np.ndarray, to_ids: np.ndarray,
                           window_size: int) -> tuple:
    """Window per (from_id, to_id) LINK, not just per to_id. Each to_id is
    pinged by multiple from_id anchors (confirmed: every miluv to_id has 2+
    distinct from_ids, row-interleaved), and NLOS is a per-link geometric
    property -- one anchor can have LOS to a tag while another doesn't.
    Windowing by to_id alone silently blends rows from different anchors
    (different physical conditions) into the same window under one label.
    Returns windows tagged by to_id (still the right leakage-holdout unit --
    holding out a to_id excludes ALL its links)."""
    X_wins, y_wins, tag_wins = [], [], []
    links = np.unique(np.column_stack([from_ids, to_ids]), axis=0)
    for fid, tid in links:
        mask = (from_ids == fid) & (to_ids == tid)
        Xt, yt = X[mask], y[mask]
        for i in range(0, len(Xt) - window_size + 1, window_size):
            window = Xt[i:i + window_size]
            X_wins.append(np.concatenate([np.mean(window, axis=0), np.std(window, axis=0)]))
            y_wins.append(yt[i + window_size - 1])
            tag_wins.append(tid)
    return np.array(X_wins), np.array(y_wins).ravel(), np.array(tag_wins)


def _make_balanced_windows(X: np.ndarray, y: np.ndarray, from_ids: np.ndarray, to_ids: np.ndarray,
                            unique_to_ids, window_size: int) -> tuple:
    """Balanced windows: for each to_id, take `window_size` consecutive rows
    from EVERY from_id observing it (e.g. 4 anchors * 10 obs = 40 obs/window
    for husky), concatenate into one block, and aggregate mean+std over the
    whole block -- so each window has equal representation from every
    observer instead of whatever mix falls out of row order."""
    X_wins, y_wins, tag_wins = [], [], []
    for tid in unique_to_ids:
        mask_tid = to_ids == tid
        fids_here = np.unique(from_ids[mask_tid])
        chunks_per_from = []
        for fid in fids_here:
            m = mask_tid & (from_ids == fid)
            Xf = X[m]
            n_chunks = len(Xf) // window_size
            chunks_per_from.append([Xf[i * window_size:(i + 1) * window_size] for i in range(n_chunks)])
        if not chunks_per_from:
            continue
        n_common = min(len(c) for c in chunks_per_from)
        yt = y[mask_tid]
        for i in range(n_common):
            combined = np.concatenate([chunks_per_from[f][i] for f in range(len(fids_here))], axis=0)
            X_wins.append(np.concatenate([np.mean(combined, axis=0), np.std(combined, axis=0)]))
            y_wins.append(yt[-1])
            tag_wins.append(tid)
    return np.array(X_wins), np.array(y_wins).ravel(), np.array(tag_wins)


def build_naive_diffs(df) -> np.ndarray:
    tx1, tx2, tx3 = df["tx1_raw"].values, df["tx2_raw"].values, df["tx3_raw"].values
    rx1, rx2, rx3 = df["rx1_raw"].values, df["rx2_raw"].values, df["rx3_raw"].values
    return np.column_stack([
        tx1 - tx2, tx1 - tx3, tx2 - tx3,
        rx1 - rx2, rx1 - rx3, rx2 - rx3,
    ])


def build_family_tagged(dataset_names: list[str], feature_fn, window_size: int = 10, windowing: str = "to_id"):
    """feature_fn(df) -> X_diffs, or (X_diffs, row_mask) if some rows must be
    dropped (e.g. build_standardized_diffs). Returns windowed X, y, per-window
    to_id tags, and the family's nlos/los/all to_id pools (deduped across all
    datasets in the family) for leave-one-tag-out holdout.

    windowing: "to_id" (window over `window_size` consecutive rows for a
    to_id, mixing whichever from_ids interleave in) | "by_link" (window per
    (from_id, to_id) pair only, never mixing anchors) | "balanced" (each
    window = `window_size` consecutive rows from EVERY from_id observing
    that to_id, concatenated -- e.g. 4 anchors * 10 obs = 40 obs/window)."""
    X_parts, y_parts, tag_parts = [], [], []
    nlos_ids, los_ids, all_ids = set(), set(), set()
    for name in dataset_names:
        ds = UwbDataset(name)
        df = ds.df_single_dataset
        result = feature_fn(df)
        if isinstance(result, tuple):
            X_diffs, row_mask = result
        else:
            X_diffs, row_mask = result, np.ones(len(df), dtype=bool)
        y = df["is_nlos"].values[row_mask]
        row_ids = df["to_id"].values[row_mask]
        if windowing == "by_link":
            from_ids = df["from_id"].values[row_mask]
            X_w, y_w, tag_w = _make_windows_by_link(X_diffs, y, from_ids, row_ids, window_size)
        elif windowing == "balanced":
            from_ids = df["from_id"].values[row_mask]
            X_w, y_w, tag_w = _make_balanced_windows(X_diffs, y, from_ids, row_ids, ds.all_to_ids, window_size)
        else:
            X_w, y_w, tag_w = _make_windows_tagged(X_diffs, y, row_ids, ds.all_to_ids, window_size)
        X_parts.append(X_w)
        y_parts.append(y_w)
        tag_parts.append(tag_w)
        nlos_ids.update(ds.nlos_to_ids)
        los_ids.update(ds.los_to_ids)
        all_ids.update(ds.all_to_ids)
    return (
        np.concatenate(X_parts), np.concatenate(y_parts), np.concatenate(tag_parts),
        sorted(nlos_ids), sorted(los_ids), sorted(all_ids),
    )


def build_standardized_diffs(df) -> tuple[np.ndarray, np.ndarray]:
    """round1/reply1/reply2 in nanoseconds, with 26-bit responder-clock
    wraparound correction applied to reply1/reply2. Rows with a still-negative
    round1 (initiator-clock diff) are dropped as corrupted/mismatched
    exchanges rather than guessed at, since tx1/rx2 are not 26-bit bounded.
    Returns (X, row_mask) where row_mask selects the kept rows.
    """
    tx1, rx1 = df["tx1_raw"].values, df["rx1_raw"].values
    tx2, rx2 = df["tx2_raw"].values, df["rx2_raw"].values
    tx3 = df["tx3_raw"].values

    round1 = rx2 - tx1
    reply1 = tx2 - rx1
    reply2 = tx3 - tx2
    reply1 = np.where(reply1 < -1e6, reply1 + RESPONDER_CLOCK_WRAP, reply1)
    reply2 = np.where(reply2 < -1e6, reply2 + RESPONDER_CLOCK_WRAP, reply2)

    row_mask = round1 > 0
    X = np.column_stack([round1, reply1, reply2])[row_mask] * TICK_NS
    return X, row_mask


def build_standardized_plus_extra_diffs(df) -> tuple[np.ndarray, np.ndarray]:
    """Standardized round1/reply1/reply2 (ns) plus fpp1/fpp2 (first-path
    power) and skew1/skew2 (clock skew) -- physically unrelated to the
    tx/rx clock-domain issue, so safe to add without reintroducing the
    absolute-offset leakage that broke the naive diffs."""
    timing, row_mask = build_standardized_diffs(df)
    extra = df[["fpp1", "fpp2", "skew1", "skew2"]].values[row_mask]
    return np.column_stack([timing, extra]), row_mask


def build_standardized_relskew_diffs(df) -> tuple[np.ndarray, np.ndarray]:
    """Standardized round1/reply1/reply2 (ns) plus fpp1/fpp2 and
    skew1-skew2 (relative clock skew between the two nodes in the same
    exchange, instead of each node's absolute skew estimate) -- offset-
    invariant by construction, the same trick that made round1/reply1/reply2
    usable across families in the first place."""
    timing, row_mask = build_standardized_diffs(df)
    fpp = df[["fpp1", "fpp2"]].values[row_mask]
    rel_skew = (df["skew1"].values - df["skew2"].values)[row_mask].reshape(-1, 1)
    return np.column_stack([timing, fpp, rel_skew]), row_mask


def build_standardized_full_diffs(df) -> tuple[np.ndarray, np.ndarray]:
    """build_standardized_plus_extra_diffs plus range/bias -- range is the
    measured TWR distance and bias is the classic NLOS signature (positive
    range bias from multipath/diffraction path lengthening). bias has a
    large per-hardware offset (miluv mean~+0.11m, husky mean~-1.77m), so
    this feature set is intended to be used with per-family z-scoring."""
    plus, row_mask = build_standardized_plus_extra_diffs(df)
    range_bias = df[["range", "bias"]].values[row_mask]
    return np.column_stack([plus, range_bias]), row_mask


def evaluate(train_name, X_train, y_train, test_name, X_test, y_test, feature_labels=FEATURE_LABELS):
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n=== Train: {train_name} ({len(y_train)} windows) -> Test: {test_name} ({len(y_test)} windows) ===")
    print(f"Train class balance (NLOS frac): {y_train.mean():.3f}")
    print(f"Test class balance (NLOS frac):  {y_test.mean():.3f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1:       {f1:.4f}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]:\n{cm}")

    top_idx = np.argsort(clf.feature_importances_)[::-1][:5]
    print("Top 5 features:", [(feature_labels[i], round(clf.feature_importances_[i], 3)) for i in top_idx])
    return acc, f1, cm


def zscore_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def zscore_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def run_loocv_within_family(name, X, y, tags, nlos_ids, los_ids, feature_labels=FEATURE_LABELS, zscore=False):
    """Leave-one-tag-out: each fold holds out one NLOS to_id + one LOS to_id
    ENTIRELY (all their windows, from every dataset in the family) as test;
    trains on the remaining tags. No to_id ever appears in both train and
    test within a fold -- avoids the tag-identity leakage a random window
    split would allow.

    zscore=True fits the z-score mean/std on the TRAIN fold only and applies
    it to both train and test, so the test fold's own statistics never leak
    into the scaler."""
    accs, f1s = [], []
    for i in range(len(nlos_ids)):
        test_ids = {nlos_ids[i], los_ids[i % len(los_ids)]}
        train_mask = ~np.isin(tags, list(test_ids))
        test_mask = np.isin(tags, list(test_ids))
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        X_train, X_test = X[train_mask], X[test_mask]
        if zscore:
            mean, std = zscore_fit(X_train)
            X_train, X_test = zscore_apply(X_train, mean, std), zscore_apply(X_test, mean, std)
        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        clf.fit(X_train, y[train_mask])
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y[test_mask], y_pred)
        f1 = f1_score(y[test_mask], y_pred, zero_division=0)
        accs.append(acc)
        f1s.append(f1)
        print(f"  fold held-out tags={sorted(test_ids)}: n_train={train_mask.sum()} n_test={test_mask.sum()} acc={acc:.3f} f1={f1:.3f}")
    print(f"{name}: LOOCV over {len(accs)} folds -> acc={np.mean(accs):.4f}+/-{np.std(accs):.4f}  f1={np.mean(f1s):.4f}+/-{np.std(f1s):.4f}")
    return np.mean(accs), np.mean(f1s)


def coral_align(X_source: np.ndarray, X_target: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """CORAL (CORrelation ALignment, Sun et al. 2016): whiten the source
    features against the source's own covariance, then re-color them with
    the target's covariance, so the source's feature *correlations* (not
    just per-feature mean/std) match the target's. Target is left unchanged
    -- only unlabeled X is used, no y."""
    Xs = X_source - X_source.mean(axis=0)
    Xt = X_target - X_target.mean(axis=0)
    d = Xs.shape[1]
    Cs = np.cov(Xs, rowvar=False) + eps * np.eye(d)
    Ct = np.cov(Xt, rowvar=False) + eps * np.eye(d)

    Us, Ss, _ = np.linalg.svd(Cs)
    Cs_inv_sqrt = Us @ np.diag(1.0 / np.sqrt(Ss)) @ Us.T
    Ut, St, _ = np.linalg.svd(Ct)
    Ct_sqrt = Ut @ np.diag(np.sqrt(St)) @ Ut.T

    return Xs @ Cs_inv_sqrt @ Ct_sqrt


def run_all_combos(feature_fn, feature_labels, set_name, align: str = "none", window_size: int = 10,
                    windowing: str = "to_id"):
    """align: "none" | "zscore" (per-family mean/std) | "coral" (per-family
    z-score, then CORAL-align the cross-family train set's covariance to the
    test set's). windowing: see build_family_tagged."""
    print(f"\n##################################################")
    print(f"########## {set_name} (window_size={window_size}, windowing={windowing}) ##########")
    print(f"##################################################")

    X_miluv, y_miluv, tags_miluv, nlos_m, los_m, _ = build_family_tagged(MILUV_DATASETS, feature_fn, window_size, windowing)
    X_husky, y_husky, tags_husky, nlos_h, los_h, _ = build_family_tagged(HUSKY_DATASETS, feature_fn, window_size, windowing)

    within_zscore = align in ("zscore", "coral")
    print("\n----- miluv vs miluv (leave-one-tag-out LOOCV) -----")
    run_loocv_within_family("miluv vs miluv", X_miluv, y_miluv, tags_miluv, nlos_m, los_m, feature_labels, within_zscore)

    print("\n----- husky vs husky (leave-one-tag-out LOOCV) -----")
    run_loocv_within_family("husky vs husky", X_husky, y_husky, tags_husky, nlos_h, los_h, feature_labels, within_zscore)

    if align == "none":
        print("\n----- miluv (train) vs husky (test) -----")
        evaluate("miluv", X_miluv, y_miluv, "husky", X_husky, y_husky, feature_labels)
        print("\n----- husky (train) vs miluv (test) -----")
        evaluate("husky", X_husky, y_husky, "miluv", X_miluv, y_miluv, feature_labels)
        return

    # Each family normalized independently (unsupervised, no y used) so a
    # per-hardware calibration offset in one family doesn't get read by the
    # model as "which family is this" instead of "is this NLOS".
    mean_m, std_m = zscore_fit(X_miluv)
    mean_h, std_h = zscore_fit(X_husky)
    X_miluv_z = zscore_apply(X_miluv, mean_m, std_m)
    X_husky_z = zscore_apply(X_husky, mean_h, std_h)

    if align == "zscore":
        print("\n----- miluv (train) vs husky (test) -----")
        evaluate("miluv", X_miluv_z, y_miluv, "husky", X_husky_z, y_husky, feature_labels)
        print("\n----- husky (train) vs miluv (test) -----")
        evaluate("husky", X_husky_z, y_husky, "miluv", X_miluv_z, y_miluv, feature_labels)
        return

    # align == "coral": align each direction's TRAIN set to the TEST set's
    # covariance (direction-specific, unlike zscore which is symmetric).
    print("\n----- miluv (train) vs husky (test) -----")
    X_miluv_to_husky = coral_align(X_miluv_z, X_husky_z)
    evaluate("miluv (CORAL->husky)", X_miluv_to_husky, y_miluv, "husky", X_husky_z, y_husky, feature_labels)

    print("\n----- husky (train) vs miluv (test) -----")
    X_husky_to_miluv = coral_align(X_husky_z, X_miluv_z)
    evaluate("husky (CORAL->miluv)", X_husky_to_miluv, y_husky, "miluv", X_miluv_z, y_miluv, feature_labels)


def run_husky_only(feature_fn, feature_labels, set_name, windowing: str, zscore: bool = False):
    print(f"\n##################################################")
    print(f"########## husky only: {set_name} (windowing={windowing}) ##########")
    print(f"##################################################")
    X_husky, y_husky, tags_husky, nlos_h, los_h, _ = build_family_tagged(HUSKY_DATASETS, feature_fn, 10, windowing)
    print(f"total windows: {len(y_husky)}  NLOS frac: {y_husky.mean():.3f}")
    run_loocv_within_family("husky vs husky", X_husky, y_husky, tags_husky, nlos_h, los_h, feature_labels, zscore)


BASE_FEATURES = ["round1", "reply1", "reply2", "fpp1", "fpp2", "skew1", "skew2"]


def build_selectable_diffs(df, selected: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Build a feature matrix from an arbitrary subset of BASE_FEATURES."""
    timing, row_mask = build_standardized_diffs(df)  # columns: round1, reply1, reply2
    timing_idx = {"round1": 0, "reply1": 1, "reply2": 2}
    extra_cols = {
        "fpp1": df["fpp1"].values, "fpp2": df["fpp2"].values,
        "skew1": df["skew1"].values, "skew2": df["skew2"].values,
    }
    cols = []
    for name in selected:
        if name in timing_idx:
            cols.append(timing[:, timing_idx[name]])
        else:
            cols.append(extra_cols[name][row_mask])
    return np.column_stack(cols), row_mask


def cross_family_f1_only(X_train, y_train, X_test, y_test) -> tuple[float, float]:
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return accuracy_score(y_test, y_pred), f1_score(y_test, y_pred, zero_division=0)


def feature_subset_search(window_size: int = 10):
    """Exhaustive search over all non-empty subsets of BASE_FEATURES (127
    combos), z-scored per family, scored on both cross-family directions.
    Ranks by average F1, but reports accuracy alongside it and flags subsets
    whose confusion matrix is lopsided (>=85% of predictions are one class)
    as likely degenerate rather than genuinely discriminative -- a high F1
    from a classifier that just predicts one class most of the time isn't a
    real win (we've hit this failure mode twice already this session)."""
    from itertools import combinations

    results = []
    for r in range(1, len(BASE_FEATURES) + 1):
        for subset in combinations(BASE_FEATURES, r):
            selected = list(subset)
            feature_fn = lambda df, sel=selected: build_selectable_diffs(df, sel)
            X_miluv, y_miluv, _, _, _, _ = build_family_tagged(MILUV_DATASETS, feature_fn, window_size)
            X_husky, y_husky, _, _, _, _ = build_family_tagged(HUSKY_DATASETS, feature_fn, window_size)

            mean_m, std_m = zscore_fit(X_miluv)
            mean_h, std_h = zscore_fit(X_husky)
            X_miluv_z = zscore_apply(X_miluv, mean_m, std_m)
            X_husky_z = zscore_apply(X_husky, mean_h, std_h)

            clf1 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            clf1.fit(X_miluv_z, y_miluv)
            pred_h = clf1.predict(X_husky_z)
            acc_mh, f1_mh = accuracy_score(y_husky, pred_h), f1_score(y_husky, pred_h, zero_division=0)
            skew_mh = max(pred_h.mean(), 1 - pred_h.mean())

            clf2 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            clf2.fit(X_husky_z, y_husky)
            pred_m = clf2.predict(X_miluv_z)
            acc_hm, f1_hm = accuracy_score(y_miluv, pred_m), f1_score(y_miluv, pred_m, zero_division=0)
            skew_hm = max(pred_m.mean(), 1 - pred_m.mean())

            avg_f1 = (f1_mh + f1_hm) / 2
            degenerate = skew_mh >= 0.85 or skew_hm >= 0.85
            results.append((avg_f1, selected, acc_mh, f1_mh, acc_hm, f1_hm, degenerate))

    results.sort(key=lambda r: r[0], reverse=True)
    print(f"\n{'avg_F1':>7} {'m->h acc/F1':>14} {'h->m acc/F1':>14}  {'deg?':>4}  features")
    print("-" * 90)
    for avg_f1, selected, acc_mh, f1_mh, acc_hm, f1_hm, degenerate in results[:20]:
        flag = "YES" if degenerate else ""
        print(f"{avg_f1:7.4f} {acc_mh:6.3f}/{f1_mh:5.3f}   {acc_hm:6.3f}/{f1_hm:5.3f}   {flag:>4}  {'+'.join(selected)}")

    non_degenerate = [r for r in results if not r[6]]
    print(f"\nBest non-degenerate subset: {'+'.join(non_degenerate[0][1])}")
    print(f"  avg_F1={non_degenerate[0][0]:.4f}  m->h: acc={non_degenerate[0][2]:.3f} f1={non_degenerate[0][3]:.3f}  "
          f"h->m: acc={non_degenerate[0][4]:.3f} f1={non_degenerate[0][5]:.3f}")
    return results


def few_shot_calibration(selected_features: list[str], n_calib_tags: int = 1, window_size: int = 10):
    """Instead of pure zero-shot transfer (source-only training, unsupervised
    z-score), mix a SMALL number of labeled target-family tags into the
    training set (source family + a few target tags), and evaluate on the
    REMAINING (held-out) target tags. Compares directly against the zero-shot
    baseline evaluated on that same held-out subset, so the two numbers are
    apples-to-apples (zero-shot's test set is restricted to match).

    n_calib_tags: number of NLOS tags (each paired with a LOS tag, so total
    labeled target tags = 2*n_calib_tags) mixed into training."""
    feature_fn = lambda df, sel=selected_features: build_selectable_diffs(df, sel)
    X_miluv, y_miluv, tags_miluv, nlos_m, los_m, _ = build_family_tagged(MILUV_DATASETS, feature_fn, window_size)
    X_husky, y_husky, tags_husky, nlos_h, los_h, _ = build_family_tagged(HUSKY_DATASETS, feature_fn, window_size)

    mean_m, std_m = zscore_fit(X_miluv)
    mean_h, std_h = zscore_fit(X_husky)
    X_miluv_z = zscore_apply(X_miluv, mean_m, std_m)
    X_husky_z = zscore_apply(X_husky, mean_h, std_h)

    def run_direction(name, X_src, y_src, X_tgt, y_tgt, tags_tgt, nlos_tgt, los_tgt):
        n = min(n_calib_tags, len(nlos_tgt), len(los_tgt))
        calib_tags = set(nlos_tgt[:n]) | set(los_tgt[:n])
        calib_mask = np.isin(tags_tgt, list(calib_tags))
        held_out_mask = ~calib_mask

        # zero-shot baseline, evaluated on the SAME held-out subset
        acc0, f1_0 = cross_family_f1_only(X_src, y_src, X_tgt[held_out_mask], y_tgt[held_out_mask])

        # few-shot: augment source training set with the labeled calib tags
        X_aug = np.concatenate([X_src, X_tgt[calib_mask]])
        y_aug = np.concatenate([y_src, y_tgt[calib_mask]])
        acc1, f1_1 = cross_family_f1_only(X_aug, y_aug, X_tgt[held_out_mask], y_tgt[held_out_mask])

        print(f"{name}: calibration tags={sorted(calib_tags)} ({calib_mask.sum()} windows), "
              f"held-out test={held_out_mask.sum()} windows")
        print(f"  zero-shot:  acc={acc0:.4f} f1={f1_0:.4f}")
        print(f"  few-shot:   acc={acc1:.4f} f1={f1_1:.4f}   (delta f1={f1_1 - f1_0:+.4f})")
        return f1_0, f1_1

    print(f"\n##################################################")
    print(f"########## Few-shot calibration: features={'+'.join(selected_features)}, n_calib_tags={n_calib_tags} ##########")
    print(f"##################################################")
    run_direction("miluv (train) -> husky (test)", X_miluv_z, y_miluv, X_husky_z, y_husky, tags_husky, nlos_h, los_h)
    run_direction("husky (train) -> miluv (test)", X_husky_z, y_husky, X_miluv_z, y_miluv, tags_miluv, nlos_m, los_m)


if __name__ == "__main__":
    for n in (1, 2):
        few_shot_calibration(["round1", "reply1", "fpp1"], n_calib_tags=n)
