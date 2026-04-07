"""
Build protein structure graphs from experimental PDB files only
Chain-aware residue metadata included
"""

import os
import torch
import numpy as np
from scipy.spatial import cKDTree
import networkx as nx
from Bio.PDB import PDBParser
from torch_geometric.utils import from_networkx

from config.constants import THREE_TO_ONE, AA_TO_INDEX
from config.settings import get_config
from data.downloader import pdb_downloader
from utils.logger import logger
from models.esm_encoder import ESM2Encoder


class GraphBuilder:
    """Build residue-level graphs from experimental protein structures only."""

    def __init__(self, device="cuda"):
        self.config = get_config()
        self.distance_threshold = self.config.parameters["distance_threshold"]
        self.graph_folder = self.config.folders["graph_folder"]

        os.makedirs(self.graph_folder, exist_ok=True)

        self.device = device
        self.parser = PDBParser(QUIET=True)
        self.esm_encoder = ESM2Encoder()

    def build_graph_from_pdb(self, pdb_id, return_residue_info=False):
        """
        Build a residue-level graph from an experimental PDB file only.
        """

        pdb_path = pdb_downloader.download_pdb(pdb_id)

        if not pdb_path or not os.path.exists(pdb_path):
            logger.warning(f"No experimental PDB found for {pdb_id}")
            return None

        try:
            structure = self.parser.get_structure(pdb_id, pdb_path)
            logger.info(f"Using experimental PDB for {pdb_id}")
        except Exception as exc:
            logger.warning(f"Failed to parse experimental PDB {pdb_id}: {exc}")
            return None

        residue_numbers = []
        positions = []
        sequence_letters = []
        residue_info = []

        for model in structure:
            for chain in model:
                chain_id = str(chain.id).strip() if chain.id else "?"
                for residue in chain:
                    if "CA" not in residue:
                        continue

                    hetero_flag, resseq, icode = residue.get_id()
                    if hetero_flag != " ":
                        continue

                    coord = residue["CA"].get_coord()
                    resname = residue.get_resname().strip()
                    aa = THREE_TO_ONE.get(resname, "X")

                    residue_numbers.append(int(resseq))
                    positions.append(coord)
                    sequence_letters.append(aa)

                    insertion_code = str(icode).strip() if icode else ""
                    residue_key = f"{chain_id}:{resseq}{insertion_code}"

                    residue_info.append({
                        "chain_id": chain_id,
                        "resname": resname,
                        "resid": int(resseq),
                        "icode": insertion_code,
                        "residue_key": residue_key
                    })

        if not positions:
            logger.warning(f"No valid Cα residues found for {pdb_id}")
            return None

        positions = np.array(positions, dtype=np.float32)

        if len(positions) == 0:
            return None

        # =========================
        # GRAPH CREATION 
        # =========================
        graph = nx.Graph()

        # Node features
        residue_ids = torch.tensor(residue_numbers, dtype=torch.long).unsqueeze(1)
        aa_indices = torch.tensor(
            [AA_TO_INDEX.get(aa, AA_TO_INDEX["X"]) for aa in sequence_letters],
            dtype=torch.long
        ).unsqueeze(1)

        esm_embeddings = None  # disabled for stability

        if esm_embeddings is not None:
            esm_embeddings = esm_embeddings.detach().clone().float()
            if esm_embeddings.shape[0] != len(sequence_letters):
                logger.error(f"ESM embedding mismatch for {pdb_id}")
                esm_embeddings = None

        if esm_embeddings is not None:
            node_features = torch.cat([residue_ids, aa_indices, esm_embeddings], dim=1)
        else:
            node_features = torch.cat([residue_ids, aa_indices], dim=1)

        # Add nodes
        for i, pos in enumerate(positions):
            graph.add_node(i, x=node_features[i], pos=pos)

        # =========================
        # FAST EDGE BUILD (KDTree)
        # =========================
        tree = cKDTree(positions)
        pairs = tree.query_pairs(r=self.distance_threshold)

        for i, j in pairs:
            dist = float(np.linalg.norm(positions[i] - positions[j]))
            graph.add_edge(i, j, weight=dist)

        # =========================
        # CONVERT TO PyG
        # =========================
        data = from_networkx(graph)

        data.x = torch.stack([graph.nodes[n]["x"] for n in graph.nodes()])
        data.pos = torch.tensor(positions, dtype=torch.float)
        data.residue_info = residue_info

        if data.edge_index.size(1) > 0:
            data.edge_attr = torch.tensor(
                [graph.edges[e]["weight"] for e in graph.edges()],
                dtype=torch.float
            ).unsqueeze(1)
        else:
            data.edge_attr = torch.empty((0, 1), dtype=torch.float)

        out_path = os.path.join(self.graph_folder, f"{pdb_id}_graph.pt")
        torch.save(data, out_path)

        logger.graph(
            f"Graph built: {pdb_id} ({data.num_nodes} nodes, {data.num_edges} edges)"
        )

        return data


graph_builder = GraphBuilder()