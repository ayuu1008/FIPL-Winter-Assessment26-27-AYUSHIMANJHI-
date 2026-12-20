import argparse
import json
from pathlib import Path

from solution.retriever import build_index
from solution.pipeline import TicketAnalyzer
from solution.evaluator import evaluate_dataset
from solution.access_control import render_ticket_view


def cmd_index(args: argparse.Namespace) -> None:
    payload = build_index(tickets_path=Path(args.tickets))
    print(f"Index built successfully with {payload['num_docs']} documents.")


def cmd_predict(args: argparse.Namespace) -> None:
    analyzer = TicketAnalyzer()
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(in_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            raw_ticket = json.loads(line)
            pred = analyzer.analyze_ticket(raw_ticket)
            fout.write(json.dumps(pred.model_dump(), ensure_ascii=False) + "\n")
            count += 1

    print(f"Processed {count} tickets -> {out_path}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    metrics = evaluate_dataset(
        gold_path=Path(args.gold),
        out_path=Path(args.out),
        predictions_out_path=Path("predictions.jsonl"),
    )
    print(json.dumps(metrics, indent=2))


def cmd_view(args: argparse.Namespace) -> None:
    pred_path = Path(args.predictions)
    target_pred = None
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("ticket_id") == args.ticket_id:
                target_pred = obj
                break

    if not target_pred:
        raise SystemExit(f"Ticket ID {args.ticket_id} not found in {pred_path}")

    view_obj = render_ticket_view(
        prediction=target_pred,
        role=args.role,
        user=args.user,
        assigned_to=args.assigned_to,
    )
    print(json.dumps(view_obj, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m solution", description="ERP AI Support Ticket Assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. index
    p_index = subparsers.add_parser("index", help="Build the KB search index")
    p_index.add_argument("--tickets", required=True, help="Path to past_tickets.json")
    p_index.set_defaults(func=cmd_index)

    # 2. predict
    p_predict = subparsers.add_parser("predict", help="Predict solutions for a JSONL file of tickets")
    p_predict.add_argument("--input", required=True, help="Input JSONL file")
    p_predict.add_argument("--output", required=True, help="Output JSONL file")
    p_predict.set_defaults(func=cmd_predict)

    # 3. evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate on gold dataset and output metrics.json")
    p_eval.add_argument("--gold", required=True, help="Path to practice_tickets.json")
    p_eval.add_argument("--out", required=True, help="Output metrics.json path")
    p_eval.set_defaults(func=cmd_evaluate)

    # 4. view
    p_view = subparsers.add_parser("view", help="View a ticket prediction with role-based access control")
    p_view.add_argument("--predictions", required=True, help="Path to predictions JSONL")
    p_view.add_argument("--ticket-id", required=True, help="Ticket ID to inspect")
    p_view.add_argument("--role", required=True, choices=["client", "support", "functional", "developer"])
    p_view.add_argument("--user", default=None, help="Viewer user ID (for developers)")
    p_view.add_argument("--assigned-to", default=None, help="Assigned developer user ID")
    p_view.set_defaults(func=cmd_view)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
