import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODULES_DIR = DATA_DIR / "modules"
PAST_TICKETS_PATH = DATA_DIR / "tickets" / "past_tickets.json"
INDEX_STORE_PATH = ROOT_DIR / ".index_cache.json"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CANDIDATE_NAME = os.getenv("CANDIDATE_NAME", "Candidate")

INPUT_COST_PER_1M = 0.15
OUTPUT_COST_PER_1M = 0.60

MODULE_FILE_TO_ID = {
    "finance.txt": "MOD-FINANCE",
    "inventory.txt": "MOD-INVENTORY",
    "sales.txt": "MOD-SALES",
    "procurement.txt": "MOD-PROCUREMENT",
    "hr_payroll.txt": "MOD-HR_PAYROLL",
}

VALID_MODULES = ["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]

BM25_WEIGHT = 0.45
TOKEN_OVERLAP_WEIGHT = 0.35
CODE_MATCH_BOOST = 0.20
TOP_K_TICKETS = 4
TOP_K_MODULES = 2
CONFIDENCE_THRESHOLD = 0.45
