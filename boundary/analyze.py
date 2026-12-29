"""Recompute all estimates offline from the small result files."""

import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE / "results"
ARMS = ["std_gpt4", "std_o200k", "std_clean", "fac_w_only"]
SEEDS = [1337, 2026, 4242]
GROUPS = ["snake", "camel"]
N = 5000


def read(file):
    return json.loads((ROOT / file).read_text())


def interval(est, boot):
    return [float(est), *np.quantile(boot, [0.025, 0.975]).tolist()]


def qwen(size, collision):
    name = ("collision-" if collision else "recall-") + size
    rows = list(map(json.loads, (ROOT / (name + ".jsonl")).read_text().splitlines()))
    assert (
        len(set((r["mode"], r["a"], r["b"]) for r in rows))
        == len(rows)
        == (24 if collision else 45)
    )
    rng = np.random.default_rng(18)
    idx = rng.integers(192, size=(N, 192))
    scores = {}
    bypair = {}
    for row in rows:
        tag = "cross" if row["a"] != row["b"] else "same"
        v = np.array([row[k] for k in ["ok", "bits", "exact", "absolute"]])
        assert v.shape == (4, 192)
        scores.setdefault(tag, {}).setdefault(row["mode"], []).append(v)
        bypair[f"{row['mode']}_{row['a']}{row['b']}"] = v.mean(1).tolist()
    out = {"directions": bypair}

    def ci(v):
        return [interval(x.mean(), x[idx].mean(1)) for x in v]

    for tag, d in scores.items():
        for mode in d:
            d[mode] = np.mean(d[mode], 0)
        out[tag] = {k: ci(v) for k, v in d.items()}
        pairs = [("clean", "native")]
        if collision:
            pairs.extend(
                [
                    ("short_long", "short_short"),
                    ("long_long", "long_short"),
                    ("long_long", "clean"),
                ]
            )
            out["interaction"] = ci(
                (d["short_long"] - d["short_short"])
                - (d["long_long"] - d["long_short"])
            )
        else:
            pairs.extend([("internal", "clean"), ("internal", "native")])
        for a, b in pairs:
            out[tag][a + "-" + b] = ci(d[a] - d[b])
    if not collision:
        out["interaction"] = ci(
            (scores["cross"]["clean"] - scores["cross"]["native"])
            - (scores["same"]["clean"] - scores["same"]["native"])
        )
    return out


def natural(size):
    rows = read(f"natural-{size}.json")
    assert len(rows) == len(set((r["group"], r["j"]) for r in rows)) == 512
    scores = {}
    for mode in ["native", "clean", "internal"]:
        x = np.array([[r[mode][k] for r in rows] for k in ["bits", "ok"]])
        assert x.shape == (2, 512, 8) and np.isfinite(x).all()
        scores[mode] = np.vstack([x.mean(-1), x[:, :, 0]])
    for a, b in [("clean", "native"), ("internal", "native"), ("internal", "clean")]:
        scores[a + "-" + b] = scores[a] - scores[b]
    idx = np.random.default_rng(519).integers(512, size=(N, 512))
    return {
        k: [interval(v.mean(), v[idx].mean(1)) for v in arr]
        for k, arr in scores.items()
    }


def adaptation():
    """Each row is one repository. Resample paired observations within each test set."""
    runs = {m: read("adapt-" + m + ".json") for m in ("native", "clean")}
    assert all(
        len(r["loss"]) == 64 and np.isfinite(r["loss"]).all() for r in runs.values()
    )
    assert runs["native"]["params"] == runs["clean"]["params"]
    rng = np.random.default_rng(178)
    out = {}
    for step in ["0", "16", "64", "original"]:
        mask = np.ones(512, dtype=bool)
        if step == "original":
            mask[read("audit.json")["original_train_exact_overlaps"]] = False
        n = int(mask.sum())
        idx = rng.integers(n, size=(N, n))
        scores = {}
        for train in runs:
            if step == "0" and train == "clean":
                continue
            for test in runs:
                r = runs[train][step][test]
                x = np.array([r["bits"], r["ok"]])
                assert x.shape == (2, 512, 8) and np.isfinite(x).all()
                scores[train + "_" + test] = x.mean(-1)[:, mask]
        scores["split_cost_after_native"] = (
            scores["native_clean"] - scores["native_native"]
        )
        if step != "0":
            scores["split_cost_after_clean"] = (
                scores["clean_clean"] - scores["clean_native"]
            )
            scores["interaction"] = (
                scores["split_cost_after_clean"] - scores["split_cost_after_native"]
            )
            scores["matched_difference"] = (
                scores["clean_clean"] - scores["native_native"]
            )
            if step != "original":
                base = runs["native"]["0"]["native"]
                frozen = np.array([base["bits"], base["ok"]]).mean(-1)
                scores["native_vs_frozen"] = scores["native_native"] - frozen
                scores["clean_vs_frozen"] = scores["clean_clean"] - frozen
        out[step] = {
            k: [interval(v.mean(), v[idx].mean(1)) for v in arr]
            for k, arr in scores.items()
        }
    return out


def scratch():
    manifest = read("manifest.json")
    repos = [r[0] for g in GROUPS for r in manifest[g]]
    assert len(set(repos)) == len(repos)
    out = {}
    rng = np.random.default_rng(154)
    weights = {}
    for g in GROUPS:
        n = len(manifest[g])
        weights[g] = rng.multinomial(n, np.ones(n) / n, N).astype(float)

    def estimate(bits, sizes, g):
        return np.r_[
            bits.sum() / sizes.sum(), (weights[g] @ bits) / (weights[g] @ sizes)
        ]

    def ci(v):
        return interval(v[0], v[1:])

    boot = {}
    for mix in ["scarce", "rich", "fixed"]:
        out[mix] = {}
        boot[mix] = {}
        for a in ARMS:
            if mix == "fixed" and a == "std_o200k":
                continue
            src = "rich" if mix == "fixed" and a == "std_gpt4" else mix
            rows = [read(f"{a}-{src}-{seed}.json") for seed in SEEDS]
            assert [r["seed"] for r in rows] == SEEDS
            if mix == "fixed":
                assert all(
                    r["tokens"] == out["rich"]["std_gpt4"]["tokens"] for r in rows
                )
            stats = {
                g: [r["eval"][g]["bpb"] for r in rows] for g in GROUPS + ["english"]
            }
            stats["code"] = np.mean([stats[g] for g in GROUPS], 0).tolist()
            stats["tokens"] = rows[0]["tokens"]
            scores = []
            for g in GROUPS:
                bits = np.mean([r["eval"][g]["bits"] for r in rows], 0)
                sizes = np.array([w[2] for w in manifest[g]])
                assert all(r["eval"][g]["bytes"] == sizes.tolist() for r in rows)
                scores.append(estimate(bits, sizes, g))
            boot[mix][a] = np.mean(scores, 0)
            assert np.isclose(boot[mix][a][0], np.mean(stats["code"]))
            out[mix][a] = stats
        for a, b in [
            (ARMS[i], ARMS[j]) for i, j in ((2, 0), (3, 2), (3, 0), (3, 1), (2, 1))
        ]:
            if b not in boot[mix]:
                continue
            out[mix][a + "-" + b] = ci(boot[mix][a] - boot[mix][b])
    out["interaction"] = ci(
        (boot["rich"]["std_clean"] - boot["rich"]["std_gpt4"])
        - (boot["scarce"]["std_clean"] - boot["scarce"]["std_gpt4"])
    )
    W = np.concatenate([weights[g] for g in GROUPS], axis=1)
    span = {}
    for mix in ("scarce", "rich"):
        span[mix] = {}
        store = {}
        for a in ARMS:
            rows = [read(f"spans-{a}-{mix}-{s}.json") for s in SEEDS]
            counts = np.array([x[0] for g in GROUPS for x in rows[0][g]])
            assert all(
                np.array_equal(counts, [x[0] for g in GROUPS for x in row[g]])
                for row in rows
            )
            bits = np.mean(
                [[x[1] for g in GROUPS for x in row[g]] for row in rows], axis=0
            )
            sizes = counts[:, :, 1]
            assert np.allclose(
                sizes.sum(1), [w[2] for g in GROUPS for w in manifest[g]]
            )
            store[a] = np.vstack([bits.sum(0) / sizes.sum(0), (W @ bits) / (W @ sizes)])
            span[mix][a] = store[a][0].tolist()
        for a, b in [("std_clean", "std_gpt4"), ("fac_w_only", "std_clean")]:
            dif = store[a] - store[b]
            contrib = dif[0] * sizes.sum(0) / sizes.sum()
            span[mix][a + "-" + b] = {
                "delta": [ci(v) for v in dif.T],
                "changed_minus_same": ci(dif[:, 2] - dif[:, 1]),
                "contribution": contrib.tolist(),
            }
    span["counts"] = counts.sum(0).tolist()
    out["spans"] = span
    return out


if __name__ == "__main__":
    out = {}
    for size in ("0.8B", "35B-A3B"):
        out["natural-" + size] = natural(size)
        out[size] = qwen(size, False)
        out["collision-" + size] = qwen(size, True)
    out["scratch"] = scratch()
    out["adaptation"] = adaptation()
    (BASE / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
