"""
Main entry point for Protein Structure Analysis Project
Experimental PDB only version
"""

import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore")

import os
import csv
import json

# Safe loading for PyTorch 2.6+
try:
    from torch.serialization import add_safe_globals
    from torch_geometric.data import Data
    add_safe_globals([Data])
except ImportError:
    pass

from config.settings import get_config
from utils.logger import logger


def get_resume_info():
    """Check existing downloads and get resume information."""
    progress_file = "data/download_progress.json"
    config = get_config()
    output_csv = config.data["output_csv"]

    stats = {}

    if os.path.exists(progress_file):
        try:
            with open(progress_file, "r") as f:
                progress = json.load(f)

            downloaded = len([p for p in progress.values() if p.get("status") == "downloaded"])
            failed = len([p for p in progress.values() if p.get("status") == "failed"])

            stats["progress"] = {
                "downloaded": downloaded,
                "failed": failed,
                "total_processed": len(progress),
            }
        except Exception as exc:
            logger.warning(f"Could not read progress file: {exc}")

    if os.path.exists(output_csv):
        try:
            with open(output_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                csv_rows = list(reader)
                stats["csv"] = {
                    "rows": len(csv_rows),
                    "ids": [row["PDB_ID"] for row in csv_rows],
                }
        except Exception as exc:
            logger.warning(f"Could not read CSV file: {exc}")

    return stats

