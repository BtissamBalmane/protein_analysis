# Protein Structure Analysis Project

A comprehensive bioinformatics project for analyzing protein structures, predicting active sites using Graph Neural Networks (GNNs), and comparing results with published models.

## 🚀 Features

- **PDB Data Fetching**: Automatically download and process protein structures from RCSB PDB
- **Graph Construction**: Build protein structure graphs based on spatial relationships
- **Active Site Prediction**: Train GNN models to predict catalytic active sites
- **Comprehensive Analysis**: Compare performance with state-of-the-art models (GraphEC, CLAPE-SMB, LABind)
- **Rich Visualizations**: Generate 10 different visualization types for data exploration
- **Modular Architecture**: Clean, maintainable code structure with JSON configuration

## 📁 Project Structure

```
protein_analysis/
├── main.py                      # Main entry point
├── config.json                  # Configuration file
├── requirements.txt             # Dependencies
│
├── config/
│   ├── __init__.py
│   ├── settings.py             # Load and manage configuration
│   └── constants.py            # Constants and mappings
│
├── data/
│   ├── __init__.py
│   ├── fetcher.py              # Fetch PDB IDs and data
│   ├── downloader.py           # Download PDB files
│   └── processor.py            # Process and extract metadata
│
├── graph/
│   ├── __init__.py
│   ├── builder.py              # Build graphs from PDB files
│   ├── labeler.py              # Label graphs with active sites
│   └── loader.py               # Load and manage graph data
│
Dataset
├── Train (~65%)        → model learns
├── Validation (~15%)   → model selection / early stopping
└── Test (~20%)         → final unbiased evaluation

├── models/
│   ├── __init__.py
│   ├── gnn.py                  # GNN model definition
│   ├── trainer.py              # Training logic
│   └── evaluator.py            # Evaluation and metrics
│
├── analysis/
│   ├── __init__.py
│   ├── comparison.py           # Compare with reference models
│   └── visualizer.py           # Create visualizations
│
└── utils/
    ├── __init__.py
    ├── file_manager.py         # File operations
    └── logger.py               # Logging utilities
```

## 🛠️ Installation

1. Extract the project files
2. Install dependencies:
```bash
pip install -r i dont know.txt
```

3. Verify configuration:
```bash
# Edit config.json if needed to adjust parameters
```

## 🎯 Usage

Run the main program:
```bash
python main.py
```

You'll be prompted to enter the number of PDB entries to process:
```
Ibtissam, dakheli l-number li bghiti (e.g., 10, 100): 10
```

## 📊 Output

The program generates:

1. **CSV File** (`pdb_full_data.csv`): Complete protein data with metadata
2. **GNN Model** (`active_site_gnn.pth`): Trained neural network weights
3. **10 Visualization Graphs**

## 👥 Authors

- Ibtissam (Original implementation)
- Refactored into modular structure

---

**Note**: This project requires internet connectivity to fetch PDB data from RCSB servers.