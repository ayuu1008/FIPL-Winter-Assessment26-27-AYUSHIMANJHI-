import json
import re
from pathlib import Path
from typing import Dict, List, Any
from rank_bm25 import BM25Okapi

from solution.config import (
    MODULES_DIR,
    PAST_TICKETS_PATH,
    INDEX_STORE_PATH,
    MODULE_FILE_TO_ID,
    BM25_WEIGHT,
    TOKEN_OVERLAP_WEIGHT,
    CODE_MATCH_BOOST,
    TOP_K_TICKETS,
    TOP_K_MODULES,
)

ERROR_CODE_PATTERN = re.compile(r"\b[A-Z]{2,5}-[A-Z]{2,5}-[0-9]{2,4}\b")
STOPWORDS = {
    "the", "is", "in", "on", "at", "to", "for", "of", "and", "a", "an",
    "it", "with", "as", "by", "this", "that", "from", "or", "be", "are",
    "was", "were", "has", "have", "had", "not", "but", "what", "when", "can"
}


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9_-]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def extract_error_codes(text: str) -> List[str]:
    return sorted(list(set(ERROR_CODE_PATTERN.findall(text.upper()))))


def build_index(tickets_path: Path = PAST_TICKETS_PATH, out_path: Path = INDEX_STORE_PATH) -> Dict[str, Any]:
    with open(tickets_path, "r", encoding="utf-8") as f:
        tickets = json.load(f)

    documents: List[Dict[str, Any]] = []

    for t in tickets:
        tid = t["ticket_id"]
        err_str = " ".join(t.get("error_codes", []))
        combined_text = (
            f"{t.get('subject', '')} {t.get('description', '')} "
            f"{t.get('attachments_text') or ''} {t.get('root_cause', '')} "
            f"{t.get('solution', '')} {err_str}"
        )
        codes = sorted(list(set(t.get("error_codes", []) + extract_error_codes(combined_text))))
        documents.append({
            "id": tid,
            "source_type": "ticket",
            "module": t.get("module", "other"),
            "resolved_by_role": t.get("resolved_by_role", "support"),
            "subject": t.get("subject", ""),
            "description": t.get("description", ""),
            "root_cause": t.get("root_cause", ""),
            "solution": t.get("solution", ""),
            "resolution_steps": t.get("resolution_steps", []),
            "error_codes": codes,
            "tokens": tokenize(combined_text),
            "raw_text": combined_text.strip(),
        })

    if MODULES_DIR.exists():
        for file_path in sorted(MODULES_DIR.glob("*.txt")):
            mod_id = MODULE_FILE_TO_ID.get(file_path.name, f"MOD-{file_path.stem.upper()}")
            content = file_path.read_text(encoding="utf-8").strip()
            documents.append({
                "id": mod_id,
                "source_type": "module_note",
                "module": file_path.stem.lower(),
                "resolved_by_role": "functional",
                "subject": f"Module Note: {file_path.stem}",
                "description": content[:300],
                "root_cause": "",
                "solution": content,
                "resolution_steps": [],
                "error_codes": extract_error_codes(content),
                "tokens": tokenize(content),
                "raw_text": content,
            })

    index_payload = {"version": "1.0", "num_docs": len(documents), "documents": documents}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(index_payload, f, indent=2, ensure_ascii=False)

    return index_payload


class HybridRetriever:
    def __init__(self, index_path: Path = INDEX_STORE_PATH):
        if not index_path.exists():
            build_index(out_path=index_path)
        with open(index_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.documents: List[Dict[str, Any]] = data["documents"]
        self.corpus_tokens = [doc["tokens"] if doc["tokens"] else ["empty"] for doc in self.documents]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(
        self,
        query_text: str,
        top_k_tickets: int = TOP_K_TICKETS,
        top_k_modules: int = TOP_K_MODULES,
    ) -> Dict[str, List[Dict[str, Any]]]:
        query_tokens = tokenize(query_text)
        query_codes = set(extract_error_codes(query_text))

        if not query_tokens:
            return {"tickets": [], "module_notes": [], "all": []}

        raw_bm25 = self.bm25.get_scores(query_tokens)
        max_bm25 = max(raw_bm25) if max(raw_bm25) > 0 else 1.0
        query_token_set = set(query_tokens)

        scored_tickets = []
        scored_modules = []

        for idx, doc in enumerate(self.documents):
            norm_bm25 = max(0.0, raw_bm25[idx] / max_bm25)
            doc_token_set = set(doc["tokens"])
            overlap = len(query_token_set & doc_token_set) / max(1, len(query_token_set))

            doc_codes = set(doc.get("error_codes", []))
            code_boost = CODE_MATCH_BOOST if (query_codes and (query_codes & doc_codes)) else 0.0

            final_score = min(1.0, round(
                (BM25_WEIGHT * norm_bm25) + (TOKEN_OVERLAP_WEIGHT * overlap) + code_boost,
                4
            ))

            item = {**doc, "relevance": final_score}
            if doc["source_type"] == "ticket":
                scored_tickets.append(item)
            else:
                scored_modules.append(item)

        scored_tickets.sort(key=lambda x: x["relevance"], reverse=True)
        scored_modules.sort(key=lambda x: x["relevance"], reverse=True)

        top_tickets = scored_tickets[:top_k_tickets]
        top_modules = scored_modules[:top_k_modules]

        return {
            "tickets": top_tickets,
            "module_notes": top_modules,
            "all": top_tickets + top_modules,
        }
