# kpt-multiview-lora-weights

Fine-tuned LoRA adapters, label-count calibration, and character-level noise-robust retrieval weights for **K-12 Math Knowledge Point Prediction** on **XES3G5M** (865 fine-grained leaf knowledge points, 6,121 train / 765 valid / 766 test).

K-12 数学知识点预测（XES3G5M，865 类）自训练模型权重仓库：包含多视角语义 LoRA 适配器（Qwen3-Embedding-0.6B / 4B）、题目标签数量分布校准器及字符级抗扰动去噪网络权重（不含公开预训练基座）。

---

## Official Evaluation Summary (`kpt_test` v1.1.0, `--require-complete`)

| Metric | Clean Test (766) | Noisy Test (766, 35% drop + 35% swap) |
| --- | ---: | ---: |
| **Strict Accuracy** | **66.58%** (510/766) | **57.44%** (440/766) |
| **Loose Accuracy** | **73.24%** (561/766) | **63.58%** (487/766) |
| **Exact Precision / Recall** | 72.52% / 67.70% | 63.10% / 56.82% |
| **Micro-F1 / Macro-F1** | 70.02% / 20.47% | 59.80% / 14.94% |
| **Hierarchical F1** | 74.69% | — |
| **Semantic F1** (`paraphrase-multilingual-MiniLM-L12-v2`) | **90.68%** | — |
| **Interaction Robustness** (`P_noisy / P_clean`) | — | **0.8702** (87.02%) |

---

## Weight Inventory (`weights/`)

All files are trained strictly on the official XES3G5M training split (6,121 questions) and are under GitHub's 100 MB single-file limit:

| Path | Files | Size | Base Model Required (Download Separately) | Description |
| --- | --- | ---: | --- | --- |
| `weights/qwen3_0.6b_lora/` | `best.pt`, `metadata.json` | 26.2 MB | `Qwen/Qwen3-Embedding-0.6B` | Task-adapted LoRA weights (rank=8) |
| `weights/qwen3_4b_semantic_lora/` | `adapter_model.safetensors`, `adapter_config.json` | 63.1 MB | `Qwen/Qwen3-Embedding-4B` | Semantic LoRA adapter in standard PEFT format (rank=8) |
| `weights/qwen3_4b_catalog_lora/` | `adapter_model.safetensors`, `adapter_config.json` | 63.1 MB | `Qwen/Qwen3-Embedding-4B` | Full-catalog decoupled multi-positive contrastive PEFT LoRA adapter (rank=8) |
| `weights/count_calibration/` | `count_model.joblib`, `selection.json` | 0.1 MB | None (`scikit-learn`) | Grouped-CV label cardinality calibrator |
| `weights/noise_robust_char/` | `full_char11231.pt`, `full_char11233.pt`, `robust_full.pt`, `cpu11231.npz`, `cpu11233.npz` | 77.1 MB | None (`PyTorch` / `NumPy`) | Character residual denoising CNN weights (seeds 11231 & 11233), robust fusion head, and CPU-exported Laplacian retrieval kernels |

> **Note on excluded large files**: Public pretrained base models (`hfl/chinese-roberta-wwm-ext`, `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Embedding-4B`) and the full-parameter RoBERTa checkpoint (~396 MB) are not committed to git history. Larger artifacts, if needed, can be attached via GitHub Releases.

---

## Loading PEFT LoRA Adapters (Example)

```python
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3-Embedding-4B"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModel.from_pretrained(base_id)
model = PeftModel.from_pretrained(base_model, "weights/qwen3_4b_catalog_lora")
```

## Integrity Verification

Verify all downloaded weights against `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt
```
