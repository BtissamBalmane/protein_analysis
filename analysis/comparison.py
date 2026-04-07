"""
Clean comparison module with chain-aware support.
If ground truth contains chains, evaluation uses chain-aware residue keys.
If not, falls back to residue-number-only mode with a warning.
"""

import os
import json
import math
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd
from colorama import Fore
from Bio.PDB import PDBParser

from config.settings import get_config
from utils.logger import logger


class ModelComparator:
    def __init__(self):
        self.config = get_config()

        if hasattr(self.config, "references"):
            self.references = self.config.references
        elif isinstance(self.config, dict):
            self.references = self.config.get("references", {})
        else:
            self.references = {}

        self.parser = PDBParser(QUIET=True)

    @staticmethod
    def _safe_float(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _load_ground_truth_row(self, pdb_id: str) -> Optional[pd.Series]:
        csv_path = self.config.data["output_csv"]

        if not os.path.exists(csv_path):
            logger.error(f"CSV not found: {csv_path}")
            return None

        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            logger.error(f"Failed to read CSV: {exc}")
            return None

        row = df[df["PDB_ID"] == pdb_id]
        if row.empty:
            logger.info(f"{pdb_id} not found in CSV")
            return None

        return row.iloc[0]

    @staticmethod
    def _parse_active_sites_with_optional_chain(active_site_value):
        """
        Returns:
            chain_keys: set like {"A:45", "B:101"}
            residue_numbers: set like {45, 101}
            has_chain_info: bool
        """
        if pd.isna(active_site_value):
            return set(), set(), False

        text = str(active_site_value).strip()
        if not text or text.lower() == "nan":
            return set(), set(), False

        chain_keys = set()

        # Matches A:45, A45, chain A residue 45
        patterns = [
            r'\b([A-Za-z])\s*:\s*(\d+)\b',
            r'\b([A-Za-z])(\d+)\b',
            r'\bchain\s*([A-Za-z])\s*residue\s*(\d+)\b'
        ]

        for pattern in patterns:
            for chain, resid in re.findall(pattern, text, flags=re.IGNORECASE):
                chain_keys.add(f"{chain.upper()}:{int(resid)}")

        residue_numbers = set(int(x) for x in re.findall(r'\d+', text))
        has_chain_info = len(chain_keys) > 0

        return chain_keys, residue_numbers, has_chain_info

    def _load_predictions(self, pdb_id: str, predictions=None) -> Optional[List[dict]]:
        if predictions is not None:
            return predictions

        pred_path = os.path.join("predictions", f"{pdb_id}_active_sites.json")
        if not os.path.exists(pred_path):
            logger.debug(f"Prediction file not found: {pred_path}")
            return None

        try:
            with open(pred_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.error(f"Could not read prediction file for {pdb_id}: {exc}")
            return None

    def _get_all_standard_residue_keys_from_pdb(self, pdb_id: str):
        pdb_file = os.path.join(self.config.folders["pdb_folder"], f"{pdb_id}.pdb")
        if not os.path.exists(pdb_file):
            return [], []

        residue_keys = set()
        residue_numbers = set()

        try:
            structure = self.parser.get_structure(pdb_id, pdb_file)
            for model in structure:
                for chain in model:
                    chain_id = str(chain.id).strip() if chain.id is not None else "?"
                    for residue in chain:
                        hetero_flag, resseq, icode = residue.get_id()
                        if hetero_flag != " ":
                            continue
                        insertion_code = str(icode).strip() if icode else ""
                        residue_keys.add(f"{chain_id}:{int(resseq)}{insertion_code}")
                        residue_numbers.add(int(resseq))
        except Exception as exc:
            logger.debug(f"Could not parse PDB {pdb_id}: {exc}")
            return [], []

        return sorted(residue_keys), sorted(residue_numbers)

    @staticmethod
    def _compute_binary_metrics(y_true, y_pred, y_score):
        TP = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
        FP = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
        FN = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
        TN = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        mcc_num = (TP * TN) - (FP * FN)
        mcc_den = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
        mcc = (mcc_num / mcc_den) if mcc_den > 0 else 0.0

        auc = 0.0
        try:
            from sklearn.metrics import roc_auc_score
            if len(set(y_true)) > 1 and len(set(y_score)) > 1:
                auc = float(roc_auc_score(y_true, y_score))
        except Exception as exc:
            logger.debug(f"AUC computation failed: {exc}")

        return {
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1": round(f1, 4),
            "MCC": round(mcc, 4),
            "AUC": round(auc, 4),
            "TP": TP,
            "FP": FP,
            "FN": FN,
            "TN": TN,
        }

    def compare_prediction_with_ground_truth(self, pdb_id: str, predictions=None):
        row = self._load_ground_truth_row(pdb_id)
        if row is None:
            return None

        gt_chain_keys, gt_residue_numbers, gt_has_chain = self._parse_active_sites_with_optional_chain(
            row["Active_Sites"]
        )

        if not gt_chain_keys and not gt_residue_numbers:
            logger.debug(f"No valid ground truth active sites for {pdb_id}")
            return None

        loaded_predictions = self._load_predictions(pdb_id, predictions)
        if not loaded_predictions:
            logger.debug(f"No predictions available for {pdb_id}")
            return None

        pred_chain_keys = set()
        pred_residue_numbers = set()
        pred_score_by_key = {}
        pred_score_by_residue = {}

        for item in loaded_predictions:
            resid = item.get("residue_number")
            if resid is None:
                continue

            resid = int(resid)
            prob = self._safe_float(item.get("probability", 0.0), 0.0)
            chain_id = str(item.get("chain_id", "")).strip().upper()
            icode = str(item.get("icode", "")).strip()

            pred_residue_numbers.add(resid)
            pred_score_by_residue[resid] = prob

            if chain_id:
                residue_key = item.get("residue_key", f"{chain_id}:{resid}{icode}")
                pred_chain_keys.add(residue_key)
                pred_score_by_key[residue_key] = prob

        if not pred_residue_numbers:
            logger.debug(f"No valid predicted residues for {pdb_id}")
            return None

        all_chain_keys, all_residue_numbers = self._get_all_standard_residue_keys_from_pdb(pdb_id)

        if gt_has_chain:
            if not all_chain_keys:
                all_chain_keys = sorted(gt_chain_keys | pred_chain_keys)

            y_true = [1 if k in gt_chain_keys else 0 for k in all_chain_keys]
            y_pred = [1 if k in pred_chain_keys else 0 for k in all_chain_keys]
            y_score = [pred_score_by_key.get(k, 0.0) for k in all_chain_keys]

            metrics = self._compute_binary_metrics(y_true, y_pred, y_score)
            metrics.update({
                "PDB_ID": pdb_id,
                "Evaluation_Mode": "chain-aware",
                "Ground_Truth_Count": len(gt_chain_keys),
                "Predicted_Count": len(pred_chain_keys),
            })
            return metrics

        logger.warning(
            f"{pdb_id}: ground truth has no chain IDs; falling back to residue-number-only evaluation."
        )

        if not all_residue_numbers:
            all_residue_numbers = sorted(gt_residue_numbers | pred_residue_numbers)

        y_true = [1 if r in gt_residue_numbers else 0 for r in all_residue_numbers]
        y_pred = [1 if r in pred_residue_numbers else 0 for r in all_residue_numbers]
        y_score = [pred_score_by_residue.get(r, 0.0) for r in all_residue_numbers]

        metrics = self._compute_binary_metrics(y_true, y_pred, y_score)
        metrics.update({
            "PDB_ID": pdb_id,
            "Evaluation_Mode": "residue-number-only",
            "Ground_Truth_Count": len(gt_residue_numbers),
            "Predicted_Count": len(pred_residue_numbers),
        })
        return metrics

    def compare_with_references(self, gnn_metrics=None, print_table=True):
        if gnn_metrics is None:
            logger.warning("No GNN metrics provided for comparison")
            return None
        print("GNN metrics: ", gnn_metrics)
        your_metrics = gnn_metrics.get("active_site", {})
        if not your_metrics:
            logger.warning("No active_site metrics found in gnn_metrics")
            return None

        rows = [
            {
                "Model": "Your GNN",
                "Task": "Active site",
                "Comparable": "Primary",
                "Precision": self._safe_float(your_metrics.get("Precision", 0.0)),
                "Recall": self._safe_float(your_metrics.get("Recall", 0.0)),
                "F1": self._safe_float(your_metrics.get("F1", 0.0)),
                "MCC": self._safe_float(your_metrics.get("MCC", 0.0)),
                "AUC": self._safe_float(your_metrics.get("AUC", 0.0)),
            }
        ]

        graph_ec = self.references.get("GraphEC", {}).get("active_site", {})
        if graph_ec:
            rows.append({
                "Model": "GraphEC",
                "Task": "Active site",
                "Comparable": "Primary",
                "Precision": self._safe_float(graph_ec.get("Precision", 0.0)),
                "Recall": self._safe_float(graph_ec.get("Recall", 0.0)),
                "F1": self._safe_float(graph_ec.get("F1", 0.0)),
                "MCC": self._safe_float(graph_ec.get("MCC", 0.0)),
                "AUC": self._safe_float(graph_ec.get("AUC", 0.0)),
            })

        clape = self.references.get("CLAPE-SMB", {}).get("binding_site", {})
        if clape:
            rows.append({
                "Model": "CLAPE-SMB",
                "Task": "Binding site",
                "Comparable": "Contextual",
                "Precision": self._safe_float(clape.get("Precision", 0.0)),
                "Recall": self._safe_float(clape.get("Recall", 0.0)),
                "F1": self._safe_float(clape.get("F1", 0.0)),
                "MCC": self._safe_float(clape.get("MCC", 0.0)),
                "AUC": self._safe_float(clape.get("AUC", 0.0)),
            })

        labind = self.references.get("LABind", {}).get("binding_site", {})
        if labind:
            rows.append({
                "Model": "LABind",
                "Task": "Binding site",
                "Comparable": "Contextual",
                "Precision": self._safe_float(labind.get("Precision", 0.0)),
                "Recall": self._safe_float(labind.get("Recall", 0.0)),
                "F1": self._safe_float(labind.get("F1", 0.0)),
                "MCC": self._safe_float(labind.get("MCC", 0.0)),
                "AUC": self._safe_float(labind.get("AUC", 0.0)),
            })

        if print_table:
            print(f"\n{Fore.CYAN}{'=' * 118}")
            print(f"{Fore.CYAN}     COMPARISON: YOUR MODEL vs RELATED RESEARCH METHODS")
            print(f"{Fore.CYAN}{'=' * 118}")
            print(f"{'Model':<14}{'Task':<16}{'Comparable':<12}{'Precision':<12}{'Recall':<10}{'F1':<10}{'MCC':<10}{'AUC':<10}")
            print("-" * 118)
            for row in rows:
                print(
                    f"{row['Model']:<14}"
                    f"{row['Task']:<16}"
                    f"{row['Comparable']:<12}"
                    f"{row['Precision']:<12.4f}"
                    f"{row['Recall']:<10.4f}"
                    f"{row['F1']:<10.4f}"
                    f"{row['MCC']:<10.4f}"
                    f"{row['AUC']:<10.4f}"
                )
            print(f"{Fore.CYAN}{'=' * 118}\n")
            print("Note: GraphEC is the closest task match. CLAPE-SMB and LABind are contextual binding-site baselines.\n")

        return (
            f"Your GNN: P={your_metrics.get('Precision', 0):.4f}, "
            f"R={your_metrics.get('Recall', 0):.4f}, "
            f"F1={your_metrics.get('F1', 0):.4f}, "
            f"MCC={your_metrics.get('MCC', 0):.4f}, "
            f"AUC={your_metrics.get('AUC', 0):.4f}"
        )


model_comparator = ModelComparator()