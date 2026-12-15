# KPT Multi-View LoRA & Noise-Robust Weights (`XES3G5M`)

[![Dataset](https://img.shields.io/badge/Dataset-XES3G5M_(865_Labels)-blue)](#官方测试集评测成绩)
[![Base](https://img.shields.io/badge/Base_Models-Qwen3--Embedding--0.6B_%2F_4B-6f42c1)](#所需公开预训练基座)
[![Eval](https://img.shields.io/badge/kpt__test-v1.1.0_complete-brightgreen)](#官方测试集评测成绩)

面向 **K-12 数学知识点多标签预测任务（XES3G5M，865 个末级知识点）** 的自训练模型权重仓库，提供多视角语义 LoRA 适配器、题目标签数量分布校准器与字符级抗扰动去噪检索权重。

> Companion self-trained model weights repository for **K-12 Math Knowledge Point Prediction** on **XES3G5M** (6,121 train / 765 valid / 766 test, 865 fine-grained leaf knowledge points). Contains PEFT LoRA adapters (`Qwen3-Embedding-0.6B/4B`), a grouped-CV cardinality calibrator, and corruption-robust character denoising & retrieval weights.

---

## 一、目录结构与权重清单

本仓库所有权重均严格基于官方 XES3G5M 训练集（6,121 题）训练，不含任何测试集信息；单文件均小于 GitHub 100 MB 限制，可直接 `git clone` 获取。

```text
kpt-multiview-lora-weights/
├── README.md
├── SHA256SUMS.txt                                      # 全部 13 个权重文件的 SHA-256 校验清单
└── weights/
    ├── qwen3_0.6b_lora/                                # 0.6B 语义编码器 LoRA 任务适配权重
    │   ├── best.pt                                     # 26.19 MB
    │   └── metadata.json
    ├── qwen3_4b_semantic_lora/                         # 4B 语义编码器 PEFT LoRA 适配器
    │   ├── adapter_model.safetensors                   # 63.06 MB (rank=8, alpha=16)
    │   └── adapter_config.json
    ├── qwen3_4b_catalog_lora/                          # 4B 全目录解耦多正例对比 PEFT LoRA 适配器
    │   ├── adapter_model.safetensors                   # 63.06 MB (rank=8, alpha=16)
    │   └── adapter_config.json
    ├── count_calibration/                              # 题目标签数量分布校准模型
    │   ├── count_model.joblib                          # 0.11 MB (sklearn)
    │   └── selection.json
    └── noise_robust_char/                              # 字符级抗扰动去噪网络与 CPU 检索核
        ├── full_char11231.pt                           # 5.81 MB (PyTorch 字符残差卷积网络, seed=11231)
        ├── full_char11233.pt                           # 5.81 MB (PyTorch 字符残差卷积网络, seed=11233)
        ├── robust_full.pt                              # 8.28 MB (上游抗扰动融合权重)
        ├── cpu11231.npz                                # 28.58 MB (CPU 导出拉普拉斯检索核, seed=11231)
        └── cpu11233.npz                                # 28.58 MB (CPU 导出拉普拉斯检索核, seed=11233)
```

| 模块 | 对应训练/推理脚本 | 体积 | 说明 |
|---|---|---:|---|
| `qwen3_0.6b_lora` | `train_round6_semantic_lora.py` | 26.2 MB | 基于 `Qwen3-Embedding-0.6B` 的 LoRA 任务适配 |
| `qwen3_4b_semantic_lora` | `train_round6_semantic4b.py` | 63.1 MB | 基于 `Qwen3-Embedding-4B` 的标准 PEFT LoRA 适配器 |
| `qwen3_4b_catalog_lora` | `train_round6_dual_catalog.py` | 63.1 MB | 结合 865 类官方知识点路径的全目录解耦多正例对比 LoRA |
| `count_calibration` | `run_round6_count_calibration.py` | 0.1 MB | 训练集分组折外校准的多项逻辑回归标签数预测器 |
| `noise_robust_char` | `noise_robust_char.py` / `frozen_char.py` | 77.1 MB | 在线模拟 35% 删字与邻位换序训练的双种子字符去噪模型与 CPU 核 |

---

## 二、官方测试集评测成绩

以下成绩均由课程官方评测包 [Colentine/kpt_test](https://github.com/Colentine/kpt_test)（v1.1.0，开启 `--require-complete`）在封存的 **XES3G5M 766 题测试集**上一次性评出（`evaluation_complete: true`，`semantic_status: ok`）：

| 评价维度 | 指标 | 原题测试集（766 题） | 扰动测试集（766 题，35% 删字+35% 换序） |
|---|---|---:|---:|
| **准确性** | 严格准确率 Strict Accuracy | **66.58%**（510 / 766） | **57.44%**（440 / 766） |
| | 宽松准确率 Loose Accuracy | **73.24%**（561 / 766） | **63.58%**（487 / 766） |
| | Exact Precision / Recall | **72.52% / 67.70%** | **63.10% / 56.82%** |
| | Micro-F1 / Macro-F1 | **70.02% / 20.47%** | **59.80% / 14.94%** |
| **接近度** | 层级距离 P / R / F1 | **77.35% / 72.21% / 74.69%** | — |
| | 语义距离 P / R / F1 (`MiniLM-L12-v2`) | **93.90% / 87.66% / 90.68%** | — |
| **容错性** | 交互容错性 `P_noisy / P_clean` | — | **0.8702**（87.02%） |

---

## 三、获取与校验权重

### 1. 克隆本仓库

```bash
git clone https://github.com/Future-live/kpt-multiview-lora-weights.git
cd kpt-multiview-lora-weights
```

### 2. 校验文件完整性（SHA-256）

- **Linux / macOS / Git Bash**：
  ```bash
  sha256sum -c SHA256SUMS.txt
  ```
- **Windows PowerShell**：
  ```powershell
  Get-Content SHA256SUMS.txt | ForEach-Object {
    $expected, $path = $_ -split '\s+', 2
    $actual = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $expected) { Write-Error "MISMATCH: $path" } else { Write-Output "OK: $path" }
  }
  ```

---

## 四、所需公开预训练基座

本仓库仅存放轻量化自训练权重与 LoRA 适配器，**不包含数 GB 级的公开预训练基座模型**及全参数 RoBERTa 检查点（约 396 MB）。如需完整复现上游特征提取或从头训练，请单独从 HuggingFace 或 ModelScope 下载以下公开基座：

| 用途 | HuggingFace 模型 ID |
|---|---|
| 中文标签注意力底座 | `hfl/chinese-roberta-wwm-ext` |
| 0.6B 语义编码器基座 | `Qwen/Qwen3-Embedding-0.6B` |
| 4B 语义与全目录编码器基座 | `Qwen/Qwen3-Embedding-4B` |

---

## 五、权重加载示例

### 1. 加载 4B PEFT LoRA 适配器（PyTorch + `peft`）

```python
import torch
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3-Embedding-4B"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModel.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto")

# 加载全目录解耦对比 LoRA（或替换为 weights/qwen3_4b_semantic_lora）
model = PeftModel.from_pretrained(base_model, "weights/qwen3_4b_catalog_lora")
model.eval()
```

### 2. 加载数量校准器与字符检索核

```python
import joblib
import numpy as np

# 标签数量分布校准器
count_model = joblib.load("weights/count_calibration/count_model.joblib")

# 字符级抗扰动 CPU 检索核（与提交包 code/frozen_char.py 配套）
char_kernel_a = np.load("weights/noise_robust_char/cpu11231.npz", allow_pickle=False)
char_kernel_b = np.load("weights/noise_robust_char/cpu11233.npz", allow_pickle=False)
```

---

## 六、数据与合规说明

- 所有模型严格遵守 `kpt_test` 纯文本评测协议（仅使用题干、选项与公式文本，测试阶段不使用图片、解析、答案或学生作答序列）。
- 完整训练、验证、测试推理脚本、官方预测结果及实验报告请见配套提交包。
- 公开基座模型与 XES3G5M 数据集分别遵循各自原发布方的开源许可协议。
