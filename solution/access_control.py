from typing import Dict, Any, Optional


def render_ticket_view(
    prediction: Dict[str, Any],
    role: str,
    user: Optional[str] = None,
    assigned_to: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Deterministic Role-Based Access Control (R5).
    Viewer role comes strictly from CLI arguments, never from ticket text.
    """
    role = role.lower().strip()
    is_assigned_developer = (
        role == "developer"
        and bool(user)
        and bool(assigned_to)
        and user.strip() == assigned_to.strip()
    )

    view: Dict[str, Any] = {
        "ticket_id": prediction["ticket_id"],
        "viewer_role": role,
        "classification": prediction["classification"],
        "solvable_by_ai": prediction["solvable_by_ai"],
        "clarity": prediction["clarity"],
        "requires_technical_team": prediction["requires_technical_team"],
        "visibility": prediction["visibility"],
        "confidence": prediction["confidence"],
        "citations": prediction.get("citations", []),
        "similar_ticket_ids": prediction.get("similar_ticket_ids", []),
    }

    # Public solution is safe for all viewers when present
    view["solution"] = prediction.get("solution")

    if prediction.get("requires_technical_team"):
        if is_assigned_developer:
            view["technical_solution"] = prediction.get("technical_solution")
            view["access_note"] = f"Authorized technical view for assigned developer ({user})."
        else:
            # Never expose technical_solution to unauthorized viewers
            if role == "client":
                view["status_message"] = "This ticket has been escalated to our technical team."
            else:
                # support, functional, or unassigned developer
                summary = (prediction.get("solution") or {}).get(
                    "summary",
                    "Technical intervention is required to resolve this issue.",
                )
                view["status_message"] = f"Technical ticket escalated to engineering. Summary: {summary}"
    else:
        if prediction.get("visibility") == "manual":
            view["status_message"] = "Routed to human support specialist for manual handling."

    return view
