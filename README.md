# practice-flwr

`practice-flwr` is a hands-on, structured workspace designed to explore, analyze, and partition datasets for Federated Learning (FL) research and applications. By leveraging the Flower framework's `flwr-datasets` library, this repository provides clean, reproducible, and interactive environments for preparing data for decentralized clients.

## 🌟 Vision & Goals
The primary goal of this project is to serve as a comprehensive toolbox and learning sandbox for:
1. **Multi-Modality Exploratory Data Analysis (EDA)**: Standardize dataset exploration across five data modalities (Image, Audio, Tabular, Text, and Multimodal).
2. **Federated Partitioning**: Visualize and practice client-side data partitioning schemes (e.g., IID, Non-IID Dirichlet, Pathological Sharding) to simulate diverse, real-world edge client distributions.
3. **Reproducible client-side data pipelines**: Build modular, clean Jupyter notebooks that can be easily plugged into local PyTorch or TensorFlow training configurations.

---

## 📂 Repository Structure

The workspace is organized by dataset modality categories and subcategories:

```text
practice-flwr/
├── 1-image-datasets/           # Image datasets (MNIST, CIFAR, Tiny ImageNet, PACS, etc.)
├── 2-audio-datasets/           # Audio datasets (Speech Commands v0.01/v0.02, Common Voice, etc.)
├── 3-tabular-datasets/         # Tabular datasets (Adult Census, Iris, ChEMBL, etc.)
├── 4-text-datasets/            # Text datasets grouped by domain
│   ├── sentiment/              #   - Sentiment analysis (Sentiment140)
│   ├── general/                #   - General text benchmarks (MBPP, HumanEval, MMLU)
│   ├── financial/              #   - Financial text (Financial Phrasebank, FiQA)
│   └── medical/                #   - Medical text (PubMed QA, MedQA)
├── 5-multimodal-datasets/      # Multimodal datasets
│   └── wireless-jamming/       #   - Wireless jamming classification (FedJam)
├── pyproject.toml              # Project dependency and python definitions
└── uv.lock                     # Lockfile for reproducible virtual environment setup
```

Each dataset folder contains a `00-eda-and-visualization.ipynb` notebook detailing:
- Environment and library verification
- Federated dataset download and loading via `flwr-datasets`
- Split and schema details
- Partition loading (Client 0)
- Custom-tailored exploratory visualization for the specific modality
- Key findings and next steps

---

## 🚀 Getting Started

### Prerequisites
Make sure you have [uv](https://github.com/astral-sh/uv) installed.

### Setup Environment
Recreate the virtual environment and synchronize dependencies:
```bash
# Delete existing virtual environment (if any) and recreate with Python 3.12
rm -rf .venv
uv venv --python 3.12

# Sync all dependencies
uv sync
```

### Run Notebooks
You can start Jupyter and run any of the `00-eda-and-visualization.ipynb` notebooks inside the folders:
```bash
uv run jupyter lab
```

---

## 🔬 Core Concepts

### Federated Dataset Loading
Using `flwr-datasets`, datasets are instantiated globally and partitioned locally:
```python
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner

# Load dataset and prepare 10 IID partitions
fds = FederatedDataset(
    dataset="uoft-cs/cifar10",
    partitioners={"train": IidPartitioner(num_partitions=10)}
)

# Load a specific client partition (e.g. Client 0)
client_partition = fds.load_partition(partition_id=0, split="train")
```

### Partitioning Strategies
Simulating data heterogeneity is key in Federated Learning. Try experimenting in the notebooks with:
- **`IidPartitioner`**: Assigns uniformly random samples to all clients.
- **`DirichletPartitioner`**: Uses a Dirichlet distribution over labels to simulate non-IID/skewed label partitions.
- **`ShardPartitioner`**: Assigns a set number of shards (containing single label classes) to each client.
