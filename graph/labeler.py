"""
Label graphs with active site information
"""
import os
import re
import torch
from config.settings import get_config
from utils.logger import logger


class GraphLabeler:
    """Label graphs with active sites"""
    
    def __init__(self):
        self.config = get_config()
        self.labeled_folder = self.config.folders['graph_labeled_folder']
    
    def label_graph(self, graph, pdb_id, active_sites_str):
        """Label graph nodes with active site information"""
        # Parse active site residues
        active_site_residues = []
        if isinstance(active_sites_str, str) and active_sites_str.strip():
            matches = re.findall(r"\d+", active_sites_str)
            active_site_residues = [int(m) for m in matches]
        
        # Create labels
        y = torch.zeros(graph.num_nodes, dtype=torch.long)
        for i in range(graph.num_nodes):
            residue_id = int(graph.x[i, 0].item())  # column 0 = residue ID
            if residue_id in active_site_residues:
                y[i] = 1
        
        graph.y = y
        
        # Save labeled graph
        out_path = os.path.join(self.labeled_folder, f"{pdb_id}_graph_labeled.pt")
        torch.save(graph, out_path)
        logger.label(f"Labeled graph ready: {pdb_id} with {y.sum().item()} active sites")
        
        return graph


graph_labeler = GraphLabeler()
