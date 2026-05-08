import json
from pathlib import Path
from datetime import datetime

HISTORY_FILE = Path("prediction_history.jsonl")


def save_prediction(record: dict):
    record["saved_at"] = datetime.now().isoformat()

    with open(HISTORY_FILE, "a") as file:
        file.write(json.dumps(record) + "\n")


def load_history():
    if not HISTORY_FILE.exists():
        return []

    with open(HISTORY_FILE, "r") as file:
        return [json.loads(line) for line in file]