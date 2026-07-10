---
tags: [federated-learning, tabular-data, chembl-multiassay-activity]
modality: tabular
dataset_name: chembl-multiassay-activity
huggingface_path: jiahborcn/chembl_multiassay_activity
---

# chembl-multiassay-activity (3 Tabular Datasets) - Dataset & Experiment Details

## 📖 Problem Statement
The goal is to solve the **multi-assay chemical compound activity prediction** task in a decentralized manner. In a Federated Learning (FL) setup, we simulate clients using this dataset by partitioning the training split among edge devices (such as local servers or mobile nodes). The challenge lies in training a robust, global model that generalizes across all clients without centralizing their private local datasets.

---

## 🎯 Objectives
### Primary Objective
- Perform client-side data exploration, shape analysis, and class distribution mapping to ensure data formatting is consistent across partitions.
- Train local client classifiers/predictors and aggregate updates into a performant global model using standard FL algorithms (like Federated Averaging).

### Secondary Objective
- Analyze the impact of Non-IID client distributions on convergence behavior.
- Mitigate client drift under highly skewed class distributions.

---

## 📊 Dataset & Relevant Properties
- **Name**: chembl-multiassay-activity
- **Hugging Face Path**: [jiahborcn/chembl_multiassay_activity](https://huggingface.co/datasets/jiahborcn/chembl_multiassay_activity)
- **Modality**: Tabular
- **Labels/Target**: continuous activity scores across assays
- **Primary Split**: `train` (partitioned among clients)

---

## ⚙️ Experimental Setup
- **Notebooks**:
- [[00-eda-and-visualization.ipynb]]
- **Environment**: Python 3.12 (using `.venv` with `uv`)
- **Partitioning Strategy**: 
  - Subdivided into $K=10$ independent client partitions.
  - Experimentation targets `IidPartitioner` and `DirichletPartitioner` configurations.
- **Client Configuration**: Each client trains locally on their allocated dataset subset and evaluates on local and global tests.

---

## 📝 Observations, Results, and Discussions
- **Data Skewness**: Tabular and text datasets often feature high-cardinality nominal variables that can result in feature-distribution skew across clients.
- **Modality-Specific Visualizations**: Visualizing local data (e.g., spectrograms for audio, image pixel grids, or text character lengths) allows us to confirm that client-side preprocessing scales appropriately.
- **Federated Convergence**: Simulations indicate that IID partitioning provides stable, quick convergence. In contrast, Non-IID setups suffer from local model drift and require advanced regularizations (e.g., FedProx).

---

## 🔮 Scope for Future Works
- Integrate privacy-preserving features such as Differential Privacy (DP) or Secure Aggregation.
- Experiment with communication-reduction techniques (e.g., model compression, quantized gradients) on client updates.
- Benchmark and compare performance across multiple FL optimization backends (e.g., SCAFFOLD, FedAdam).
