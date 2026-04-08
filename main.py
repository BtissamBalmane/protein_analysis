"""
Main entry point for Protein Structure Analysis Project
Experimental PDB only version
"""

import warnings

from process_single_pdb import process_single_pdb
from get_resume_info import get_resume_info
from save_results_to_csv import save_results_to_csv
from train_gnn_pipeline import train_gnn_pipeline

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore")

import os
import csv
import time
import random
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

# Safe loading for PyTorch 2.6+
try:
    from torch.serialization import add_safe_globals
    from torch_geometric.data import Data
    add_safe_globals([Data])
except ImportError:
    pass

from config.settings import init_config, get_config
from data.fetcher import pdb_fetcher
from data.processor import data_processor
from analysis.comparison import model_comparator
from utils.logger import logger
from utils.file_manager import file_manager


def main():
    """Main execution function with resume capability."""
    init_config()
    config = get_config()

    skip_download = "--skip-download" in sys.argv
    if skip_download:
        logger.blue("\n🚩 Skip download flag detected — running only analysis...")
        output_csv = config.data["output_csv"]

        if os.path.exists(output_csv):
            try:
                with open("models/gnn_metrics.json", "r") as f:
                    gnn_metrics = json.load(f)
            except Exception:
                gnn_metrics = None

            if gnn_metrics and isinstance(gnn_metrics, dict):
                model_comparator.compare_with_references(output_csv, gnn_metrics)
            else:
                logger.warning("⚠️ No trained model metrics found — skipping comparison")

        logger.success("✅ Analysis complete!")
        return

    logger.blue(f"📝 Log file: {logger.log_file}")
    logger.blue("\n" + "=" * 60)
    logger.blue("📊 PROTEIN STRUCTURE ANALYSIS - RESUME MODE")
    logger.blue("=" * 60)

    stats = get_resume_info()
    if stats.get("progress"):
        logger.blue(
            f"📈 Previous session: {stats['progress']['downloaded']} downloaded, "
            f"{stats['progress']['failed']} failed"
        )

    if stats.get("csv"):
        logger.blue(f"📁 Existing CSV: {stats['csv']['rows']} entries")

    try:
        total_target = int(input("\nEnter any number you want (e.g., 10, 100): "))
    except ValueError:
        total_target = 10
        logger.error("Invalid input. Defaulting to 10.")

    print("\n" + "-" * 40)
    print("Select download mode:")
    print("1. Fresh start (ignore all cache)")
    print("2. Use cache + resume (recommended)")
    print("3. Skip already downloaded")
    print("-" * 40)

    mode = input("Choice (1-3, default=2): ").strip() or "2"
    if mode not in ["1", "2", "3"]:
        logger.warning("Invalid mode. Using default (2).")
        mode = "2"

    results = []
    existing_ids = set()
    existing_count = 0

    if mode in ["2", "3"] and stats.get("csv"):
        try:
            with open(config.data["output_csv"], "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                existing_results = list(reader)
                results.extend(existing_results)
                existing_ids = {row["PDB_ID"] for row in existing_results}
                existing_count = len(existing_results)

            logger.success(f"📁 Loaded {existing_count} existing entries from CSV")

            if mode == "3":
                total_target = max(0, total_target - existing_count)
                if total_target > 0:
                    logger.info(f"🔄 Need {total_target} more entries")
                else:
                    logger.info(f"✅ Already have {existing_count} entries (target reached)")
        except Exception as exc:
            logger.error(f"Failed to load existing CSV: {exc}")

    force_refresh = (mode == "1")
    logger.info(f"📥 Fetching PDB IDs (force refresh: {force_refresh})...")

    pdb_ids = pdb_fetcher.get_all_pdb_ids(force_refresh=force_refresh)
    if not pdb_ids:
        logger.error("Could not fetch PDB list from RCSB.")
        return

    initial_count = len(pdb_ids)
    if mode in ["2", "3"] and existing_ids:
        pdb_ids = [pid for pid in pdb_ids if pid not in existing_ids]
        filtered_count = len(pdb_ids)
        logger.info(f"🔄 Filtered out {initial_count - filtered_count} already processed IDs")

    random.shuffle(pdb_ids)

    actual_total_needed = total_target + existing_count if mode == "2" else total_target

    result_lock = Lock()
    stop_flag = [False]
    max_workers = 1
    use_cache = (mode != "1")

    logger.blue(f"\n🚀 Starting processing with {max_workers} workers")
    logger.blue(f"📈 Target: {actual_total_needed} total entries ({existing_count} already in CSV)")
    logger.blue(f"📦 Cache mode: {'Enabled' if use_cache else 'Disabled'}")
    logger.blue("🧬 Structure mode: Experimental PDB only (ESMFold disabled)")

    start_time = time.time()

    # ✅ Limit number of PDBs (smart limit)
    limit = max(200, total_target * 10)
    pdb_ids = pdb_ids[:limit]

    # ✅ Start multithreading
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                process_single_pdb,
                pid,
                results,
                result_lock,
                stop_flag,
                actual_total_needed if mode == "2" else total_target,
                use_cache,
            )
            for pid in pdb_ids
        ]

        last_update = time.time()

        while not stop_flag[0]:
            time.sleep(0.5)

            current_time = time.time()
            if current_time - last_update > 10:
                elapsed = int(current_time - start_time)

                with result_lock:
                    current_count = len(results)
                    remaining = (
                        actual_total_needed - current_count
                        if mode == "2"
                        else total_target - (current_count - existing_count)
                    )

                if remaining > 0:
                    logger.info(
                        f"⏳ Processing... {current_count}/{actual_total_needed} "
                        f"({remaining} remaining) - {elapsed}s elapsed"
                    )
                    last_update = current_time

            if all(f.done() for f in futures):
                break

    new_results_count = len(results) - existing_count
    if new_results_count <= 0:
        logger.warning("⚠️ No new data added.")

        if len(results) > 0:
            logger.info(f"Using existing {len(results)} entries for analysis")
        else:
            logger.error("❌ No data available for analysis.")
            return

    output_file = config.data["output_csv"]
    save_results_to_csv(results, output_file)

    stats = data_processor.get_download_stats()
    logger.magenta(f"\n📊 FINAL STATISTICS")
    logger.magenta(f"   Total entries in CSV: {len(results)}")
    logger.magenta(f"   New entries added: {new_results_count}")
    logger.magenta(f"   Successfully downloaded: {stats.get('successfully_downloaded', 0)}")
    logger.magenta(f"   Failed downloads: {stats.get('failed', 0)}")
    logger.magenta(f"   Cached files: {stats.get('cached_files', 0)}")

    if stats.get("total_attempted", 0) > 0:
        success_rate = (stats.get("successfully_downloaded", 0) / stats.get("total_attempted", 1)) * 100
        logger.magenta(f"   Success rate: {success_rate:.1f}%")

    logger.info("PyMOL visualization will be used separately. Skipping graph generation.")

    logger.blue("\n🧠 Training GNN model...")
    gnn_metrics = train_gnn_pipeline()

    logger.blue("\n📈 Comparing with reference models...")
    #model_comparator.compare_with_references(gnn_metrics)

    if mode == "1":
        logger.info("🧹 Cleaning up temporary files...")
        folders_to_clean = [
            config.folders["graph_folder"],
            config.folders["graph_labeled_folder"],
        ]
        file_manager.cleanup_folders(folders_to_clean)
    else:
        logger.info("💾 Keeping cached data for future use")

    total_time = int(time.time() - start_time)
    logger.success(f"\n✅ All tasks completed in {total_time} seconds!")
    logger.success(f"📁 Data saved to: {output_file}")


if __name__ == "__main__":
    main()