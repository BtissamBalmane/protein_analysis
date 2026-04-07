"""
PyMOL Visualization for Predicted Active Sites
Creates .pml scripts to load and visualize predictions in PyMOL.
Supports optional pocket assignment visualization from the trained model.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch

from config.settings import init_config, get_config
from graph.builder import graph_builder
from utils.logger import logger


def ensure_visualization_dir() -> Path:
    out_dir = Path("visualizations")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def safe_rel_path(path: str) -> str:
    """Return a PyMOL-friendly path string."""
    return str(Path(path)).replace("\\", "/")


def group_predictions(
    predictions: List[dict],
    threshold: float,
) -> tuple[list, list, list, list]:
    """
    Group predictions into active/high/medium/low sets.

    Active residues are those above the user threshold.
    Confidence bands are based on absolute probability ranges.
    """
    valid = [
        p for p in predictions
        if isinstance(p, dict)
        and "residue_number" in p
        and "probability" in p
    ]
    valid.sort(
        key=lambda x: (-float(x["probability"]), int(float(x["residue_number"])))
    )

    active = [p for p in valid if float(p["probability"]) >= threshold]
    high = [p for p in active if float(p["probability"]) >= 0.7]
    medium = [p for p in active if 0.5 <= float(p["probability"]) < 0.7]
    low = [p for p in active if threshold <= float(p["probability"]) < 0.5]
    return active, high, medium, low


def _append_selection_block(script_parts: list, name: str, residues: List[int], color: str,
                            show_mode: str, extra_lines: Optional[List[str]] = None) -> None:
    if not residues:
        return
    residues_str = " or ".join(f"(chain {r['chain_id']} and resi {r['residue_number']})" for r in residues)
    block = [
        f"select {name}, {residues_str}",
        f"color {color}, {name}",
        f"show {show_mode}, {name}",
    ]
    if extra_lines:
        block.extend(extra_lines)
    script_parts.append("\n".join(block))


def create_pymol_script(
    pdb_id: str,
    predictions: List[dict],
    pdb_path: str,
    pocket_assignments: Optional[Dict[int, int]] = None,
    output_script: Optional[str] = None,
    threshold: float = 0.5,
    visualize_pockets: bool = True,
) -> Optional[str]:
    """
    Create a PyMOL script to visualize predicted active sites and optional pockets.
    """
    out_dir = ensure_visualization_dir()
    output_script = output_script or str(out_dir / f"{pdb_id}_active_sites.pml")

    active_residues, high_conf, medium_conf, low_conf = group_predictions(predictions, threshold)

    if not active_residues:
        logger.warning(f"No active sites predicted for {pdb_id} at threshold {threshold}")
        return None

    pdb_path_str = safe_rel_path(pdb_path)
    png_path = safe_rel_path(str(out_dir / f"{pdb_id}_active_sites.png"))
    pse_path = safe_rel_path(str(out_dir / f"{pdb_id}_active_sites.pse"))

    header = f"""# ============================================================================
# PyMOL Visualization: {pdb_id}
# Predicted Active Sites
# ============================================================================
# Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
# Threshold: {threshold}
# Active sites found: {len(active_residues)}
#   - High confidence (>=0.7): {len(high_conf)}
#   - Medium confidence (0.5-0.7): {len(medium_conf)}
#   - Low confidence ({threshold:.2f}-0.5): {len(low_conf)}
# ============================================================================

reinitialize
load {pdb_path_str}, {pdb_id}
hide everything, all
show cartoon, {pdb_id}
color gray90, {pdb_id}

bg_color white
set ray_shadow, 0
set ambient, 0.5
set direct, 0.5
set specular, 0.3
set label_size, 12
set label_color, black
set label_font_id, 5
"""

    parts = [header]

    # Predicted active sites
    _append_selection_block(
        parts,
        "high_conf",
        high_conf,
        "firebrick",
        "spheres",
        ["set sphere_scale, 0.5, high_conf"],
    )
    for p in high_conf[:10]:
        parts.append(f'label resi {int(p["residue_number"])}, "{int(p["residue_number"])}\\n{float(p["probability"]):.2f}"')

    _append_selection_block(
        parts,
        "medium_conf",
        medium_conf,
        "orange",
        "sticks",
        ["set stick_radius, 0.2, medium_conf"],
    )

    if low_conf:
        _append_selection_block(
            parts,
            "low_conf",
            low_conf,
            "yellow",
            "sticks",
            ["set stick_radius, 0.15, low_conf"],
        )

    # Optional pocket visualization
    if visualize_pockets and pocket_assignments:
        unique_pockets = sorted(set(int(v) for v in pocket_assignments.values()))
        pocket_colors = [
            "blue", "green", "cyan", "magenta", "teal",
            "purple", "salmon", "lime", "marine", "olive",
        ]

        parts.append(
            f"\n# Pocket visualization\n# {len(unique_pockets)} pockets identified\n"
        )

        for i, pocket_id in enumerate(unique_pockets):
            residues = sorted(int(r) for r, pid in pocket_assignments.items() if int(pid) == pocket_id)
            if not residues:
                continue
            color = pocket_colors[i % len(pocket_colors)]
            residues_str = "+".join(str(r) for r in residues)
            parts.append(
                "\n".join([
                    f"# Pocket {pocket_id}",
                    f"select pocket_{pocket_id}, resi {residues_str}",
                    f"color {color}, pocket_{pocket_id}",
                    f"show surface, pocket_{pocket_id}",
                    f"set surface_transparency, 0.6, pocket_{pocket_id}",
                    f"set surface_color, {color}, pocket_{pocket_id}",
                ])
            )

        parts.append('print("=" * 60)')
        parts.append('print("POCKET ASSIGNMENTS:")')
        for i, pocket_id in enumerate(unique_pockets[:10]):
            color = pocket_colors[i % len(pocket_colors)]
            count = sum(1 for _, pid in pocket_assignments.items() if int(pid) == pocket_id)
            parts.append(f'print("  Pocket {pocket_id}: {color} ({count} residues)")')

    # Surface and view
    focus_target = "high_conf"
    if not high_conf and medium_conf:
        focus_target = "medium_conf"
    elif not high_conf and not medium_conf:
        focus_target = pdb_id

    parts.append(
        f"""
show surface, {pdb_id}
set surface_color, gray, {pdb_id}
set surface_transparency, 0.7, {pdb_id}
show cartoon, {pdb_id}

orient {focus_target}
zoom {focus_target}, 10
turn y, -30
turn x, 20

png {png_path}, width=1200, height=900, dpi=300, ray=1
save {pse_path}

print("=" * 60)
print("Visualization for {pdb_id} complete!")
print("Active sites found: {len(active_residues)}")
print("  - High confidence (>=0.7): {len(high_conf)}")
print("  - Medium confidence (0.5-0.7): {len(medium_conf)}")
print("  - Low confidence ({threshold:.2f}-0.5): {len(low_conf)}")
"""
    )
    if visualize_pockets and pocket_assignments:
        parts.append(f'print("  - Pockets identified: {len(set(pocket_assignments.values()))}")')
    parts.append(f'print("Image saved: {png_path}")')
    parts.append(f'print("Session saved: {pse_path}")')
    parts.append('print("=" * 60)')

    script = "\n\n".join(parts)
    with open(output_script, "w", encoding="utf-8") as f:
        f.write(script)

    logger.success(f"PyMOL script created: {output_script}")
    return output_script


def get_pocket_assignments(pdb_id: str, model=None, device=None) -> Optional[Dict[int, int]]:
    """
    Extract pocket assignments from the trained model, if available.
    """
    try:
        data = graph_builder.build_graph_from_pdb(pdb_id)
        if data is None:
            return None

        if model is None or device is None:
            return None

        data = data.to(device)
        model.eval()

        with torch.no_grad():
            if not hasattr(model, "cluster_residues_by_distance"):
                return None

            pockets = model.cluster_residues_by_distance(data.pos)
            if pockets is None:
                return None

            pocket_assignments: Dict[int, int] = {}
            if hasattr(data, "x") and data.x is not None:
                residue_numbers = data.x[:, 0].detach().cpu().numpy().astype(int)
            else:
                residue_numbers = list(range(1, int(data.num_nodes) + 1))

            for i, mask in enumerate(pockets):
                pocket_id = i + 1
                indices = torch.where(mask)[0].detach().cpu().tolist()
                for idx in indices:
                    if idx < len(residue_numbers):
                        pocket_assignments[int(residue_numbers[idx])] = pocket_id

            return pocket_assignments or None

    except Exception as e:
        logger.debug(f"Could not get pocket assignments for {pdb_id}: {e}")
        return None


def load_predictions(pred_file: str) -> Optional[List[dict]]:
    try:
        with open(pred_file, "r", encoding="utf-8") as f:
            predictions = json.load(f)
        if not isinstance(predictions, list):
            logger.error(f"Prediction file is not a list: {pred_file}")
            return None
        return predictions
    except Exception as exc:
        logger.error(f"Failed to load predictions from {pred_file}: {exc}")
        return None


def load_model(model_path: Optional[str]):
    if not model_path:
        return None, None
    if not os.path.exists(model_path):
        logger.warning(f"Model path not found: {model_path}")
        return None, None

    try:
        from models.gnn import ActiveSiteGNN

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ActiveSiteGNN().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        logger.info(f"Model loaded on {device}")
        return model, device
    except Exception as exc:
        logger.warning(f"Could not load model for pocket visualization: {exc}")
        return None, None


def visualize_single_pdb(
    pdb_id: str,
    model=None,
    device=None,
    threshold: float = 0.5,
    visualize_pockets: bool = True,
):
    """
    Create visualization for a single PDB.
    """
    config = get_config()
    pred_file = Path("predictions") / f"{pdb_id}_active_sites.json"
    if not pred_file.exists():
        logger.error(f"Prediction file not found: {pred_file}")
        return None

    predictions = load_predictions(str(pred_file))
    if not predictions:
        logger.warning(f"No predictions for {pdb_id}")
        return None

    pdb_path = Path(config.folders["pdb_folder"]) / f"{pdb_id}.pdb"
    if not pdb_path.exists():
        logger.error(f"PDB file not found: {pdb_path}")
        return None

    pocket_assignments = None
    if visualize_pockets and model is not None:
        pocket_assignments = get_pocket_assignments(pdb_id, model, device)

    script_file = create_pymol_script(
        pdb_id=pdb_id,
        predictions=predictions,
        pdb_path=str(pdb_path),
        pocket_assignments=pocket_assignments,
        threshold=threshold,
        visualize_pockets=visualize_pockets,
    )

    if script_file:
        print(f"\nPyMOL command:")
        print(f"  pymol {script_file}")
        print("\nManual loading:")
        print(f"  pymol {safe_rel_path(str(pdb_path))}")
        print(f"  Then run: @{safe_rel_path(script_file)}")

    return script_file


def visualize_all(
    threshold: float = 0.5,
    model_path: Optional[str] = None,
    visualize_pockets: bool = True,
):
    """
    Create visualizations for all PDBs with prediction files.
    """
    config = get_config()
    predictions_dir = Path("predictions")
    if not predictions_dir.exists():
        logger.error("Predictions directory not found. Run batch prediction first.")
        return []

    model, device = (None, None)
    if visualize_pockets:
        model, device = load_model(model_path)

    pred_files = sorted(predictions_dir.glob("*_active_sites.json"))
    if not pred_files:
        logger.error("No prediction files found.")
        return []

    logger.info(f"Found {len(pred_files)} PDBs with predictions")

    scripts: List[str] = []
    for pred_file in pred_files:
        pdb_id = pred_file.name.replace("_active_sites.json", "")
        predictions = load_predictions(str(pred_file))
        if not predictions:
            continue

        pdb_path = Path(config.folders["pdb_folder"]) / f"{pdb_id}.pdb"
        if not pdb_path.exists():
            logger.warning(f"Skipping {pdb_id}: missing PDB file at {pdb_path}")
            continue

        pocket_assignments = None
        if visualize_pockets and model is not None:
            pocket_assignments = get_pocket_assignments(pdb_id, model, device)

        script = create_pymol_script(
            pdb_id=pdb_id,
            predictions=predictions,
            pdb_path=str(pdb_path),
            pocket_assignments=pocket_assignments,
            threshold=threshold,
            visualize_pockets=visualize_pockets,
        )
        if script:
            scripts.append(script)

    out_dir = ensure_visualization_dir()
    master_script = out_dir / "ALL_PDBS.pml"
    with open(master_script, "w", encoding="utf-8") as f:
        f.write("# Master script to load all visualizations\n")
        f.write("# Run: pymol visualizations/ALL_PDBS.pml\n\n")
        for script in scripts:
            f.write(f"@{safe_rel_path(script)}\n")

    logger.success(f"Created {len(scripts)} visualizations")
    logger.info(f"Master script: {master_script}")

    print("\nPyMOL command:")
    print(f"  pymol {safe_rel_path(str(master_script))}")

    return scripts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create PyMOL visualizations for predicted active sites"
    )
    parser.add_argument("--pdb", type=str, help="Single PDB ID to visualize")
    parser.add_argument("--all", action="store_true", help="Visualize all PDBs")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold (default: 0.5)")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained model (for pocket visualization)")
    parser.add_argument("--no-pockets", action="store_true",
                        help="Disable pocket visualization")
    args = parser.parse_args()

    init_config()

    visualize_pockets = not args.no_pockets
    model, device = (None, None)
    if visualize_pockets and args.model:
        model, device = load_model(args.model)

    if args.pdb:
        visualize_single_pdb(
            pdb_id=args.pdb,
            model=model,
            device=device,
            threshold=args.threshold,
            visualize_pockets=visualize_pockets,
        )
    elif args.all:
        visualize_all(
            threshold=args.threshold,
            model_path=args.model,
            visualize_pockets=visualize_pockets,
        )
    else:
        print("Usage:")
        print("  python visualize_prediction.py --pdb 1ABC")
        print("  python visualize_prediction.py --all")
        print("  python visualize_prediction.py --all --model model.pth")
        print("  python visualize_prediction.py --pdb 1ABC --threshold 0.6")
        print("  python visualize_prediction.py --pdb 1ABC --no-pockets")