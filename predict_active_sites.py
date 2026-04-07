"""
Batch active-site prediction using experimental PDB structures only
Chain-aware + pocket-aware prediction output
FAST + STABLE VERSION
"""

import os
import json
import time
import argparse
import random
import gc
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor

from config.settings import init_config, get_config
from graph.builder import graph_builder
from models.gnn import ActiveSiteGNN
from utils.logger import logger
from analysis.comparison import model_comparator


# ========================
# UTILITIES
# ========================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_all_pdbs():
    config = get_config()
    pdb_dir = config.folders["pdb_folder"]

    if not os.path.exists(pdb_dir):
        logger.error(f"PDB folder not found: {pdb_dir}")
        return []

    return sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(pdb_dir)
        if f.lower().endswith(".pdb")
    )


# ========================
# MODEL
# ========================

def load_model(model_path, device):
    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        return None

    try:
        model = ActiveSiteGNN().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        logger.info(f"Loaded model from: {model_path}")
        return model
    except Exception as exc:
        logger.error(f"Failed to load model: {exc}")
        return None


# ========================
# SINGLE PREDICTION
# ========================

def predict_single_pdb(
    pdb_id,
    model,
    device,
    threshold=0.5,
    save_predictions=True,
    include_pockets=True,
):
    try:
        data = graph_builder.build_graph_from_pdb(pdb_id)

        if data is None:
            logger.warning(f"Skipping {pdb_id}: no structure.")
            return None

        # ❗ Prevent crash
        if data.edge_index is None or data.edge_index.size(1) == 0:
            logger.warning(f"Skipping {pdb_id}: empty graph.")
            return None

        residue_info = getattr(data, "residue_info", None)
        if residue_info is None or len(residue_info) != data.num_nodes:
            logger.error(f"Invalid residue_info for {pdb_id}")
            return None

        data = data.to(device)

        # ✅ FIXED MODEL CALL
        with torch.no_grad():
            logits = model(data)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

            pocket_ids = None
            if include_pockets and hasattr(model, "get_pocket_attention"):
                try:
                    pocket_ids = model.get_pocket_attention(data)
                except Exception:
                    pocket_ids = None

        predictions = []

        for i, prob in enumerate(probs):
            if prob >= threshold:
                info = residue_info[i]

                item = {
                    "chain_id": info["chain_id"],
                    "residue_number": int(info["resid"]),
                    "icode": info.get("icode", ""),
                    "residue_key": info["residue_key"],
                    "resname": info.get("resname", "UNK"),
                    "probability": float(prob),
                }

                if pocket_ids is not None and i < len(pocket_ids):
                    item["pocket_id"] = int(pocket_ids[i])

                predictions.append(item)

        # ✅ Sort by confidence
        predictions = sorted(
            predictions, key=lambda x: x["probability"], reverse=True
        )

        # Save
        if save_predictions:
            os.makedirs("predictions", exist_ok=True)
            out_file = os.path.join(
                "predictions", f"{pdb_id}_active_sites.json"
            )
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(predictions, f, indent=2)

        logger.info(f"{pdb_id}: {len(predictions)} active residues")

        cleanup_memory()

        return {
            "pdb_id": pdb_id,
            "predictions": predictions,
            "num_nodes": int(data.num_nodes),
            "num_edges": int(data.num_edges),
        }

    except Exception as exc:
        logger.error(f"Prediction failed for {pdb_id}: {exc}")
        cleanup_memory()
        return None


# ========================
# BATCH PREDICTION
# ========================

def run_batch_prediction(
    threshold=0.5,
    limit=None,
    pdb_ids=None,
    seed=42,
    include_pockets=True,
):
    start_time = time.time()

    init_config()
    set_seed(seed)
    cleanup_memory()

    config = get_config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load model
    model = load_model(config.model["model_save_path"], device)
    if model is None:
        return

    # Get PDBs
    selected_pdbs = pdb_ids if pdb_ids else get_all_pdbs()

    if not selected_pdbs:
        logger.error("No PDBs found.")
        return

    # ✅ SAFE LIMIT
    if limit is not None:
        selected_pdbs = selected_pdbs[:limit]
    else:
        selected_pdbs = selected_pdbs[:500]

    total = len(selected_pdbs)

    print("\n" + "=" * 60)
    print("🔬 ACTIVE-SITE PREDICTION")
    print("=" * 60)
    print(f"Total PDBs : {total}")
    print(f"Threshold  : {threshold}")
    print(f"Device     : {device}")
    print("=" * 60)

    results = []
    failed = 0

    # ✅ MULTITHREADING
    max_workers = min(4, os.cpu_count() or 2)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                predict_single_pdb,
                pdb_id,
                model,
                device,
                threshold,
                True,
                include_pockets,
            )
            for pdb_id in selected_pdbs
        ]

        for idx, future in enumerate(futures, start=1):
            result = future.result()
            results.append(result)

            if result is None:
                failed += 1

            if idx % 10 == 0 or idx == total:
                valid = len([r for r in results if r is not None])
                print(f"Progress: {idx}/{total} | Valid: {valid} | Failed: {failed}")

    elapsed = round(time.time() - start_time, 2)

    print("\n" + "=" * 60)
    print("📊 SUMMARY")
    print("=" * 60)
    print(f"Processed : {total}")
    print(f"Valid     : {len([r for r in results if r is not None])}")
    print(f"Failed    : {failed}")
    print(f"Time      : {elapsed}s")
    print("=" * 60)
    print("✅ DONE!")


# ========================
# CLI
# ========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pdb", type=str, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pockets", action="store_true")

    args = parser.parse_args()

    run_batch_prediction(
        threshold=max(0.4, min(args.threshold, 0.7)),  # smarter threshold
        limit=args.limit,
        pdb_ids=args.pdb,
        seed=args.seed,
        include_pockets=not args.no_pockets,
    )