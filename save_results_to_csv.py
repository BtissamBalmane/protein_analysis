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

# Safe loading for PyTorch 2.6+
try:
    from torch.serialization import add_safe_globals
    from torch_geometric.data import Data
    add_safe_globals([Data])
except ImportError:
    pass

from config.settings import get_config
from utils.logger import logger


def save_results_to_csv(results, output_file):
    """Save results to CSV file."""
    logger.info(f"Output file path: {output_file}")

    if not results:
        logger.warning("No results to save.")
        return

    logger.magenta(f"\n💾 Saving {len(results)} complete rows to {output_file}")

    config = get_config()
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=config.data["required_fields"])
        writer.writeheader()
        writer.writerows(results)

    logger.success(f"Done. You now have {len(results)} complete rows.")
