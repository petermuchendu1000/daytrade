"""Unit tests for src.models.cv — purged k-fold + combinatorial purged CV."""
from __future__ import annotations
import sys, traceback
import numpy as np
import pandas as pd
from src.models.cv import PurgedKFold, PurgedKFoldError, combinatorial_purged_indices

PASSED = 0; FAILED = 0

def expect(name, fn):
    global PASSED, FAILED
    try:
        fn(); print(f"  [PASS] {name}"); PASSED += 1
    except AssertionError as e:
        print(f"  [FAIL] {name}: {e}"); FAILED += 1
    except Exception as e:
        print(f"  [ERROR] {name}: {type(e).__name__}: {e}"); traceback.print_exc(); FAILED += 1

def expect_raises(name, exc_type, fn):
    global PASSED, FAILED
    try:
        fn(); print(f"  [FAIL] {name}: no raise"); FAILED += 1
    except exc_type:
        print(f"  [PASS] {name}: raised {exc_type.__name__}"); PASSED += 1
    except Exception as e:
        print(f"  [FAIL] {name}: got {type(e).__name__}: {e}"); FAILED += 1


def make_samples(n=20, holding_minutes=60, start="2024-06-03"):
    """n samples spaced 1 hour apart, each with `holding_minutes` label horizon."""
    base = pd.Timestamp(start, tz="UTC")
    entries = pd.to_datetime([base + pd.Timedelta(hours=i) for i in range(n)], utc=True)
    exits = entries + pd.Timedelta(minutes=holding_minutes)
    return pd.DataFrame({"entry_time": entries, "exit_time": exits})


def section(t): print(f"\n[group] {t}")


# -------- PurgedKFold --------

def test_basic_split():
    section("PurgedKFold basic")
    samples = make_samples(n=20, holding_minutes=10)  # short horizon, minimal overlap
    pkf = PurgedKFold(n_splits=4, embargo_pct=0.0)
    splits = list(pkf.split(samples))

    expect("yields n_splits folds", lambda: assert_eq(len(splits), 4))

    def case_no_overlap():
        for tr, te in splits:
            assert len(set(tr) & set(te)) == 0, "train/test overlap"
    expect("no train/test index overlap", case_no_overlap)

    def case_each_sample_in_one_test():
        all_test = np.concatenate([te for _, te in splits])
        assert len(all_test) == len(samples), f"expected {len(samples)} test indices, got {len(all_test)}"
        assert len(set(all_test)) == len(all_test), "duplicate test indices across folds"
    expect("each sample appears in exactly one test fold", case_each_sample_in_one_test)


def test_purge_overlap():
    section("PurgedKFold purging")

    # 20 samples, 1h apart, 5h holding. Each sample's label spans 5 future bars.
    # With 4 folds (5 samples each), purging removes train samples whose
    # [entry, exit] overlaps the test window.
    samples = make_samples(n=20, holding_minutes=5*60)
    pkf = PurgedKFold(n_splits=4, embargo_pct=0.0)
    splits = list(pkf.split(samples, return_stats=True))

    def case_purging_actually_purges():
        # For middle folds, purging should remove some training samples
        any_purged = any(s.n_train_purged_overlap > 0 for _, _, s in splits)
        assert any_purged, "expected some purging given 5h horizon vs 1h spacing"
    expect("at least one fold has overlap-purges", case_purging_actually_purges)

    def case_no_label_horizon_overlap():
        entries = samples["entry_time"].values
        exits = samples["exit_time"].values
        for tr, te, _ in splits:
            test_start = entries[te].min()
            test_end = exits[te].max()
            for i in tr:
                # Purged means train sample's label horizon must NOT overlap test window
                if not (exits[i] < test_start or entries[i] > test_end):
                    raise AssertionError(
                        f"train idx {i} [{entries[i]}, {exits[i]}] overlaps "
                        f"test window [{test_start}, {test_end}]"
                    )
    expect("no surviving train sample's label horizon overlaps any test window",
           case_no_label_horizon_overlap)


def test_embargo():
    section("PurgedKFold embargo")
    samples = make_samples(n=20, holding_minutes=10)
    # 5% embargo of 19h total span ≈ 57 min — should cut ~1 sample after each test fold
    pkf = PurgedKFold(n_splits=4, embargo_pct=0.05)
    splits = list(pkf.split(samples, return_stats=True))

    def case_embargo_purges_some():
        total_emb = sum(s.n_train_purged_embargo for _, _, s in splits)
        assert total_emb > 0, "expected at least one embargo-purge"
    expect("embargo removes at least one training sample across folds",
           case_embargo_purges_some)


def test_validation():
    section("PurgedKFold validation")
    expect_raises("n_splits<2 raises", PurgedKFoldError, lambda: PurgedKFold(n_splits=1))
    expect_raises("embargo_pct<0 raises", PurgedKFoldError, lambda: PurgedKFold(embargo_pct=-0.1))
    expect_raises("embargo_pct>0.5 raises", PurgedKFoldError, lambda: PurgedKFold(embargo_pct=0.6))

    def bad_samples():
        df = pd.DataFrame({"entry_time": pd.to_datetime(["2024-01-01"], utc=True),
                            "exit_time": pd.to_datetime(["2023-01-01"], utc=True)})
        list(PurgedKFold(n_splits=2).split(df))
    expect_raises("exit < entry raises", PurgedKFoldError, bad_samples)

    def too_few():
        df = make_samples(n=2)
        list(PurgedKFold(n_splits=5).split(df))
    expect_raises("fewer samples than n_splits raises", PurgedKFoldError, too_few)

    def missing_cols():
        df = pd.DataFrame({"foo": [1, 2, 3]})
        list(PurgedKFold(n_splits=2).split(df))
    expect_raises("missing entry/exit columns raises", PurgedKFoldError, missing_cols)


# -------- Combinatorial purged --------

def test_combinatorial():
    section("combinatorial_purged_indices")

    samples = make_samples(n=24, holding_minutes=30)
    paths = list(combinatorial_purged_indices(samples, n_groups=6, n_test=2, embargo_pct=0.01))

    # C(6, 2) = 15 paths
    expect("yields C(n_groups, n_test) paths", lambda: assert_eq(len(paths), 15))

    def case_no_overlap():
        for tr, te in paths:
            assert len(set(tr) & set(te)) == 0, "train/test overlap in CPCV path"
    expect("CPCV: no train/test index overlap", case_no_overlap)

    def case_purging_works():
        entries = samples["entry_time"].values
        exits = samples["exit_time"].values
        for tr, te in paths:
            te_groups_starts = entries[te]
            te_groups_ends = exits[te]
            for i in tr:
                # Train sample shouldn't overlap any test sample's window
                if ((exits[i] >= te_groups_starts) & (entries[i] <= te_groups_ends)).any():
                    raise AssertionError(f"train idx {i} overlaps test in some path")
    expect("CPCV: no train sample overlaps any test sample's window", case_purging_works)


def assert_eq(a, b):
    if a != b: raise AssertionError(f"{a} != {b}")
    return True


def main():
    print("=" * 72); print("cv (purged k-fold + CPCV) unit tests"); print("=" * 72)
    test_basic_split()
    test_purge_overlap()
    test_embargo()
    test_validation()
    test_combinatorial()
    print(f"\nRESULTS: {PASSED} passed, {FAILED} failed")
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
