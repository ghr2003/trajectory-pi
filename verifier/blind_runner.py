"""Randomized multi-round blind evaluation runner and post-hoc scoring utilities."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from harness.verifier import VerificationBundle, VerifierVerdict, validate_blind_bundle
from verifier.adapter import IndependentVisualVerifierAdapter
from verifier.evidence_pack import build_blind_bundle, make_anonymous_id


@dataclass(frozen=True)
class BlindSampleSpec:
    sample_key: str
    reference_window_s: tuple[float, float]
    composite_triptych_images: tuple[str, ...]
    kinematic_and_contact_facts: dict[str, Any]
    embodiment_proportions: dict[str, Any]


def load_blind_manifest(manifest_path: str | Path) -> list[BlindSampleSpec]:
    """Load anonymized sample specifications from an external JSON manifest outside git."""
    p = Path(manifest_path).expanduser().resolve()
    doc = json.loads(p.read_text(encoding="utf-8"))
    raw_samples = doc.get("samples") if isinstance(doc, Mapping) else doc
    if not isinstance(raw_samples, list):
        raise ValueError(f"Expected 'samples' list in manifest: {p}")

    specs: list[BlindSampleSpec] = []
    for item in raw_samples:
        if not isinstance(item, Mapping):
            raise ValueError("Manifest sample entry must be an object")
        key = str(item["sample_key"]).strip()
        bundle_file = item.get("bundle_path")
        if bundle_file:
            bf = Path(str(bundle_file))
            if not bf.is_absolute():
                bf = (p.parent / bf).resolve()
            bdoc = json.loads(bf.read_text(encoding="utf-8"))
        else:
            bdoc = item
        imgs = []
        for img_raw in bdoc.get("composite_triptych_images") or ():
            ip = Path(str(img_raw))
            if not ip.is_absolute():
                ip = (p.parent / ip).resolve()
            imgs.append(str(ip))
        win = bdoc["reference_window_s"]
        specs.append(
            BlindSampleSpec(
                sample_key=key,
                reference_window_s=(float(win[0]), float(win[1])),
                composite_triptych_images=tuple(imgs),
                kinematic_and_contact_facts=dict(bdoc["kinematic_and_contact_facts"]),
                embodiment_proportions=dict(bdoc["embodiment_proportions"]),
            )
        )
    return specs


def verdict_to_dict(verdict: VerifierVerdict) -> dict[str, Any]:
    return {
        "anonymous_id": verdict.anonymous_id,
        "overall_status": verdict.overall_status,
        "findings": [
            {
                "time_range_s": [float(f.time_range_s[0]), float(f.time_range_s[1])],
                "objective_discrepancy": f.objective_discrepancy,
                "evidence_refs": list(f.evidence_refs),
                "severity": f.severity,
            }
            for f in verdict.findings
        ],
        "latency_s": float(verdict.latency_s),
        "token_usage": dict(verdict.token_usage),
    }


def run_blind_evaluation(
    samples: Sequence[BlindSampleSpec],
    adapter: IndependentVisualVerifierAdapter,
    output_dir: str | Path,
    *,
    rounds: int = 2,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Execute blinded randomized evaluation rounds and persist every raw response & verdict."""
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    out_p = Path(output_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_p / "blind_verdicts.jsonl"
    mapping_path = out_p / "blind_mapping_private.json"

    rng = random.Random(seed)
    all_records: list[dict[str, Any]] = []
    private_map: list[dict[str, Any]] = []

    for r_idx in range(1, rounds + 1):
        order = list(samples)
        rng.shuffle(order)
        for sample in order:
            anon_id = make_anonymous_id(f"r{r_idx}_anon")
            bundle: VerificationBundle = build_blind_bundle(
                anonymous_id=anon_id,
                reference_window_s=sample.reference_window_s,
                composite_triptych_images=sample.composite_triptych_images,
                kinematic_and_contact_facts=sample.kinematic_and_contact_facts,
                embodiment_proportions=sample.embodiment_proportions,
            )
            validate_blind_bundle(bundle)
            ts_utc = datetime.now(timezone.utc).isoformat()
            verdict, meta = adapter.review_candidate_with_metadata(bundle)

            record = {
                "round": r_idx,
                "timestamp_utc": ts_utc,
                "anonymous_id": anon_id,
                "sample_key": sample.sample_key,
                "reference_window_s": list(sample.reference_window_s),
                "image_count": len(bundle.composite_triptych_images),
                "verdict": verdict_to_dict(verdict),
                "meta": meta,
            }
            all_records.append(record)
            private_map.append({
                "round": r_idx,
                "anonymous_id": anon_id,
                "sample_key": sample.sample_key,
            })

            per_call_path = out_p / f"round_{r_idx}_{anon_id}.json"
            per_call_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    mapping_path.write_text(json.dumps(private_map, indent=2) + "\n", encoding="utf-8")
    return all_records


def score_blind_results(
    records: Sequence[Mapping[str, Any]],
    ground_truth_by_key: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Post-evaluation scoring strictly separated from verifier inference."""
    if not records:
        return {"total_calls": 0}

    per_sample: dict[str, list[Mapping[str, Any]]] = {}
    latencies: list[float] = []
    image_counts: list[int] = []
    in_toks: list[int] = []
    out_toks: list[int] = []
    cache_toks: list[int] = []
    tot_toks: list[int] = []

    exact_matches = 0
    defect_expected = 0
    defect_detected = 0
    clean_total = 0
    clean_false_positives = 0

    for rec in records:
        key = str(rec["sample_key"])
        per_sample.setdefault(key, []).append(rec)
        verdict = rec["verdict"]
        status = str(verdict["overall_status"])
        meta = rec.get("meta") or {}
        latencies.append(float(meta.get("wall_latency_s", verdict.get("latency_s", 0.0))))
        image_counts.append(int(rec.get("image_count", meta.get("image_count", 0))))
        tu = verdict.get("token_usage") or {}
        in_toks.append(int(tu.get("input_tokens", 0)))
        out_toks.append(int(tu.get("output_tokens", 0)))
        cache_toks.append(int(tu.get("cache_read_tokens", 0)))
        tot_toks.append(int(tu.get("total_tokens", 0)))

        gt = ground_truth_by_key.get(key)
        if gt:
            exp_status = str(gt["expected_overall_status"])
            if status == exp_status:
                exact_matches += 1
            if exp_status == "NEEDS_REVISION":
                defect_expected += 1
                if status == "NEEDS_REVISION":
                    defect_detected += 1
            if bool(gt.get("is_clean_control")):
                clean_total += 1
                if status == "NEEDS_REVISION":
                    clean_false_positives += 1

    consistent_samples = 0
    per_sample_summary: dict[str, Any] = {}
    for key, recs in sorted(per_sample.items()):
        statuses = [str(r["verdict"]["overall_status"]) for r in recs]
        unanimous = len(set(statuses)) == 1
        if unanimous:
            consistent_samples += 1
        per_sample_summary[key] = {
            "rounds": len(recs),
            "statuses": statuses,
            "unanimous": unanimous,
            "blocking_counts": [
                sum(1 for f in r["verdict"]["findings"] if f["severity"] == "BLOCKING")
                for r in recs
            ],
            "advisory_counts": [
                sum(1 for f in r["verdict"]["findings"] if f["severity"] == "ADVISORY")
                for r in recs
            ],
        }

    total_calls = len(records)
    return {
        "total_calls": total_calls,
        "status_accuracy": round(exact_matches / total_calls, 4) if total_calls else 0.0,
        "defect_recall": round(defect_detected / defect_expected, 4) if defect_expected else None,
        "clean_control_false_positive_rate": (
            round(clean_false_positives / clean_total, 4) if clean_total else None
        ),
        "cross_round_consistency_rate": (
            round(consistent_samples / len(per_sample), 4) if per_sample else 0.0
        ),
        "per_sample_summary": per_sample_summary,
        "cost_and_latency_profile": {
            "latency_s_mean": round(sum(latencies) / total_calls, 3),
            "latency_s_min": round(min(latencies), 3),
            "latency_s_max": round(max(latencies), 3),
            "latency_s_total": round(sum(latencies), 3),
            "images_per_call_mean": round(sum(image_counts) / total_calls, 2),
            "input_tokens_mean": round(sum(in_toks) / total_calls, 1),
            "output_tokens_mean": round(sum(out_toks) / total_calls, 1),
            "cache_read_tokens_mean": round(sum(cache_toks) / total_calls, 1),
            "total_tokens_mean": round(sum(tot_toks) / total_calls, 1),
            "total_tokens_sum": sum(tot_toks),
        },
    }


__all__ = [
    "BlindSampleSpec",
    "load_blind_manifest",
    "run_blind_evaluation",
    "score_blind_results",
    "verdict_to_dict",
]
