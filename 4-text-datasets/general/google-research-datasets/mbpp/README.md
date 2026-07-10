---
tags: [federated-learning, text-data, mbpp, general]
modality: text
dataset_name: mbpp
huggingface_path: google-research-datasets/mbpp
---

# mbpp (4 Text Datasets) - Dataset & Experiment Details

## 📖 Problem Statement
The goal is to solve the **Mostly Basic Python Problems for code generation** task in a decentralized manner. In a Federated Learning (FL) setup, we simulate clients using this dataset by partitioning the training split among edge devices (such as local servers or mobile nodes). The challenge lies in training a robust, global model that generalizes across all clients without centralizing their private local datasets.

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
- **Name**: mbpp
- **Hugging Face Path**: [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp)
- **Modality**: Text
- **Labels/Target**: Python coding problems and associated test cases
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
