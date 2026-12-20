import json
from pathlib import Path
from typing import Dict, Any, List

from solution.config import CANDIDATE_NAME
from solution.pipeline import TicketAnalyzer


def compute_f1(y_true: List[bool], y_pred: List[bool]) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))

    if (tp + fp) == 0 and (tp + fn) == 0:
        return 1.0
    if (2 * tp + fp + fn) == 0:
        return 0.0
    return (2 * tp) / (2 * tp + fp + fn)


def evaluate_dataset(gold_path: Path, out_path: Path, predictions_out_path: Path | None = None) -> Dict[str, Any]:
    with open(gold_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    analyzer = TicketAnalyzer()
    predictions = []
    solvable_matches = 0
    clarity_true: List[bool] = []
    clarity_pred: List[bool] = []
    tech_true: List[bool] = []
    tech_pred: List[bool] = []
    citation_hits = 0
    citation_eligible = 0
    total_cost = 0.0
    latencies: List[float] = []

    for idx, item in enumerate(dataset, start=1):
        inp = item["input"]
        gold = item["gold"]
        pred = analyzer.analyze_ticket(inp)
        pred_dict = pred.model_dump()
        predictions.append(pred_dict)

        print(
            f"[{idx}/{len(dataset)}] {inp['ticket_id']} | "
            f"solvable={pred.solvable_by_ai.value} (gold={gold['solvable_by_ai']}) | "
            f"clear={pred.clarity.is_clear} (gold={gold['is_clear']}) | "
            f"tech={pred.requires_technical_team} (gold={gold['requires_technical_team']}) | "
            f"latency={pred.telemetry.latency_ms}ms"
        )

        # 1. Solvability accuracy
        if pred.solvable_by_ai.value == gold["solvable_by_ai"]:
            solvable_matches += 1

        # 2. Clarity F1 (positive class = unclear ticket -> is_clear is False)
        clarity_true.append(not gold["is_clear"])
        clarity_pred.append(not pred.clarity.is_clear)

        # 3. Technical routing F1 (positive class = requires_technical_team is True)
        tech_true.append(bool(gold["requires_technical_team"]))
        tech_pred.append(bool(pred.requires_technical_team))

        # 4. Citation hit rate (only where gold.relevant_source_ids is non-empty)
        gold_sources = set(gold.get("relevant_source_ids", []))
        if gold_sources:
            citation_eligible += 1
            pred_sources = {c.id for c in pred.citations}
            if gold_sources & pred_sources:
                citation_hits += 1

        # 5. Average cost per ticket
        total_cost += pred.telemetry.cost_usd
        latencies.append(pred.telemetry.latency_ms)

    n = len(dataset)
    metrics_payload = {
        "schema_version": "1.0",
        "candidate_name": CANDIDATE_NAME,
        "dataset": gold_path.name,
        "n_tickets": n,
        "metrics": {
            "solvability_accuracy": round(solvable_matches / max(1, n), 4),
            "clarity_f1": round(compute_f1(clarity_true, clarity_pred), 4),
            "technical_routing_f1": round(compute_f1(tech_true, tech_pred), 4),
            "citation_hit_rate": round(citation_hits / citation_eligible, 4) if citation_eligible > 0 else 0.0,
            "avg_cost_usd_per_ticket": round(total_cost / max(1, n), 4),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    if predictions_out_path:
        with open(predictions_out_path, "w", encoding="utf-8") as f:
            for p in predictions:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    within_15s = sum(1 for ms in latencies if ms <= 15000)
    print(f"\nEvaluation complete! {within_15s}/{n} tickets processed within 15s (avg {round(sum(latencies)/max(1, n), 1)} ms).")
    return metrics_payload
