import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.utils import dropout_adj
from config.settings import get_config
from sklearn.cluster import DBSCAN
import numpy as np


class ActiveSiteGNN(torch.nn.Module):
    """
    PocketGAT-ESM: Enhanced Hybrid Model for Enzyme Active Site Prediction
    Architecture Overview:
    1. ESM-2 Sequence Embeddings
    2. Multi-layer GAT for learning residue relationships
    3. Pocket Clustering via DBSCAN
    4. Pocket-Level and Residue-Level Prediction
    5. Adaptive Fusion Mechanism
    """

    def __init__(self, num_aa=None, hidden_dim=None, esm_dim=480):
        super().__init__()
        self.config = get_config()

        self.num_aa = num_aa or self.config.model['num_aa']
        self.hidden_dim = hidden_dim or self.config.model['hidden_dim']
        self.pocket_eps = self.config.model.get('pocket_eps', 8.0)  # Distance threshold for pocket clustering
        self.min_samples = self.config.model.get('min_samples', 1)  # Minimum samples for DBSCAN clustering

        # 1. ESM-2 and Amino Acid Embedding Layers
        self.aa_embed = torch.nn.Embedding(self.num_aa, 32)  # Amino acid embedding
       # self.esm_proj = torch.nn.Linear(esm_dim, 128)  # Project ESM-2 embeddings (480d → 128d)

        self.input_dim = 32   # Input dimension: 32 (AA) + 128 (ESM-2)

        # 2. Multi-layer GAT Layers
        self.conv1 = GATConv(self.input_dim, self.hidden_dim, heads=4, concat=True)
        self.conv2 = GATConv(self.hidden_dim * 4, self.hidden_dim, heads=1, concat=False)
        self.conv3 = GATConv(self.hidden_dim, self.hidden_dim, heads=1, concat=False)

        # 3. Pocket-Level Prediction (Using DBSCAN clusters)
        self.pocket_predictor = torch.nn.Sequential(
            torch.nn.Linear(self.hidden_dim, self.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_dim, 2)  # 2 classes: active / non-active
        )

        # 4. Residue-Level Classifier
        self.residue_classifier = torch.nn.Linear(self.hidden_dim, 2)

        # 5. Adaptive Fusion Gate
        self.fusion_gate = torch.nn.Sequential(
            torch.nn.Linear(self.hidden_dim, 1),
            torch.nn.Sigmoid()
        )

        # Dropout layers to prevent overfitting
        self.dropout = torch.nn.Dropout(p=0.5)

    def cluster_residues_by_distance(self, pos):
        """
        Cluster residues into pockets using DBSCAN
        """
        if len(pos) == 0:  # Handle empty input (edge case)
            return []

        coords = pos.detach().cpu().numpy()
        clustering = DBSCAN(eps=self.pocket_eps, min_samples=self.min_samples).fit(coords)
        labels = clustering.labels_

        pockets = []
        for label in np.unique(labels):
            if label == -1:
                continue
            mask = torch.tensor(labels == label, device=pos.device, dtype=torch.bool)
            pockets.append(mask)

        return pockets

    def get_pocket_attention(self, data):
        """
        Extract pocket assignments for interpretability
        """
        with torch.no_grad():
            pos = data.pos
            pockets = self.cluster_residues_by_distance(pos)
            pocket_assignments = torch.zeros(len(pos), dtype=torch.long, device=pos.device)

            for pocket_id, mask in enumerate(pockets, 1):
                pocket_assignments[mask] = pocket_id

            return pocket_assignments.cpu().numpy()

    def forward(self, data):
        aa_indices = data.x[:, 1].long()
        x_aa = self.aa_embed(aa_indices)

        pos = data.pos

        # ================= INPUT FEATURES (FIXED) =================
        x = x_aa  # ✅ ONLY AA FEATURES

        # ================= GAT =================
        x = F.elu(self.conv1(x, data.edge_index))
        x = self.dropout(x)

        x = F.elu(self.conv2(x, data.edge_index))
        x = self.dropout(x)

        x = F.elu(self.conv3(x, data.edge_index))

        residue_emb = x

        # ================= POCKET =================
        pockets = self.cluster_residues_by_distance(pos)
        pocket_pred = torch.zeros((residue_emb.size(0), 2), device=residue_emb.device)

        for mask in pockets:
            if mask.sum() == 0:
                continue
            pocket_feat = residue_emb[mask].mean(dim=0, keepdim=True)
            pocket_out = self.pocket_predictor(pocket_feat)
            pocket_pred[mask] = pocket_out.repeat(mask.sum(), 1)

        # ================= FUSION =================
        gate = self.fusion_gate(residue_emb)
        res_logits = self.residue_classifier(residue_emb)

        final_logits = gate * pocket_pred + (1 - gate) * res_logits

        return final_logits
