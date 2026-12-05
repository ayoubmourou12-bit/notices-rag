"""FR-42 : détection de dérive sur la distribution des requêtes et scores de récupération."""
import json
from pathlib import Path

from scipy.stats import ks_2samp


def compute_drift(
    reference: list[dict],
    current: list[dict],
    features: tuple[str, ...] = ("query_words", "top_score"),
    p_value_threshold: float = 0.05,
) -> dict:
    """Compare référence et production via Evidently (ou test KS de repli)."""
    if not reference or not current:
        return {"drift_detected": False, "features": {}, "reason": "échantillon vide"}

    try:
        import pandas as pd
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        ref_df = pd.DataFrame(reference)[list(features)]
        cur_df = pd.DataFrame(current)[list(features)]
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df, current_data=cur_df)
        raw = report.as_dict()
        dataset_drift = raw["metrics"][0]["result"]["dataset_drift"]
        return {"backend": "evidently", "drift_detected": bool(dataset_drift), "raw": raw["metrics"][0]["result"]}
    except ImportError:
        pass

    details = {}
    any_drift = False
    for feat in features:
        ref_vals = [float(r[feat]) for r in reference if feat in r]
        cur_vals = [float(c[feat]) for c in current if feat in c]
        if len(ref_vals) < 2 or len(cur_vals) < 2:
            details[feat] = {"drifted": False, "p_value": 1.0}
            continue
        stat, p_val = ks_2samp(ref_vals, cur_vals)
        drifted = bool(p_val < p_value_threshold)
        any_drift = any_drift or drifted
        details[feat] = {
            "drifted": drifted,
            "ks_stat": round(float(stat), 4),
            "p_value": round(float(p_val), 4),
            "ref_mean": round(sum(ref_vals) / len(ref_vals), 4),
            "cur_mean": round(sum(cur_vals) / len(cur_vals), 4),
        }
    return {"backend": "scipy_ks", "drift_detected": any_drift, "features": details}


def main(
    ref_path: str = "data/eval/drift_reference.json",
    cur_path: str = "data/eval/drift_current.json",
    out_path: str = "data/eval/drift_report.json",
) -> dict:
    ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
    cur = json.loads(Path(cur_path).read_text(encoding="utf-8"))
    res = compute_drift(ref, cur)
    Path(out_path).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
