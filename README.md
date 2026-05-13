# qwen-toolcall-sft

一个面向初学者的 **Function Call / Tool Calling SFT 微调学习项目**。

本项目使用 `Qwen/Qwen2.5-1.5B-Instruct` 作为默认模型，基于 **Transformers Trainer + PEFT/LoRA** 完成工具调用监督微调。项目目标不是训练一个最强模型，而是用尽量简洁的代码，帮助学习者完整理解：

```text
数据集加载 → 工具调用数据转换 → assistant-only labels → LoRA 训练 → SwanLab 观察 → 工具调用测试
```

本项目旨在尽量降低显存和代码理解门槛，经作者和小伙伴实测`6/8g`显存即可完整运行本项目喵🐱

---

## 项目结构

```text
qwen-toolcall-sft/
├── README.md
├── requirements.txt
├── data/
│   └── glaive_toolcall_zh_1k.json
├── notebooks/
│   └── qwen2_5_1_5b_toolcall_sft.ipynb
```

说明：

- `README.md`：项目说明和运行指南。
- `requirements.txt`：项目依赖。
- `data/glaive_toolcall_zh_1k.json`：工具调用训练数据。
- `notebooks/qwen2_5_1_5b_toolcall_sft.ipynb`：完整训练流程。
- `output/`：训练输出目录，保存 LoRA adapter 和 checkpoint。

---

## 环境准备

安装依赖：

```bash
pip install -r requirements.txt
```

```txt
torch
transformers
datasets
accelerate
peft
modelscope
swanlab
```

---

## 数据集准备

本项目使用数据集为：glaive函数调用数据集中文版：[https://huggingface.co/datasets/llamafactory/glaive_toolcall_zh](https://huggingface.co/datasets/llamafactory/glaive_toolcall_zh)

数据集存放在data目录下，如下所示：

```text
data/glaive_toolcall_zh_1k.json
```

数据集中每条样本主要包含两个字段：

```text
tools
conversations
```

其中：

- `tools`：当前样本可用的工具列表；
- `conversations`：用户请求、模型工具调用、工具返回结果和最终回答。

一个典型样本的逻辑如下：

```text
human          用户提出需求
function_call  模型输出工具调用 JSON
observation    工具返回结果
gpt            模型基于工具结果给出最终回答
```

---

## 快速开始

### 1. 登录 SwanLab

如果需要在线观察训练过程，先登录 SwanLab：

```bash
swanlab login
```

Notebook 中会使用 `SwanLabCallback` 记录训练指标。

### 2. 运行 Notebook

Notebook 按照以下顺序组织：

```text
1. 安装与导入依赖
2. 从 ModelScope 下载 Qwen2.5-1.5B-Instruct
3. 加载 tokenizer 和 model
4. 加载 glaive_toolcall_zh_1k.json
5. 构造 function call SFT 数据
6. 检查 assistant-only labels
7. 配置 DataCollator
8. 配置 LoRA
9. 配置 Trainer 和 SwanLab
10. 开始训练
11. 保存 LoRA adapter
12. 简单测试工具调用效果
```

---

## 训练

### 1. 为什么要构造 labels？

对于 causal language model，训练时模型会根据前面的 token 预测后面的 token。

普通做法可能会让整段文本都参与 loss，但在工具调用微调中，我们不希望模型学习复述：

```text
system prompt
user 输入
observation 工具返回
```

我们真正希望模型学习的是：

```text
assistant 的工具调用 JSON
assistant 的最终回答
```

因此本项目采用 assistant-only labels。

---

### 2. assistant-only labels 是什么？

本项目中，每条样本会被转换成类似下面的结构：

```text
system: 工具说明                      labels = -100
user: 用户问题                        labels = -100
assistant: 工具调用 JSON              labels = 正常 token id
user: 工具返回结果                    labels = -100
assistant: 最终回答                   labels = 正常 token id
```

其中 `-100` 是 PyTorch / Transformers 中常用的 ignore index，表示该位置不参与 loss 计算。

---

### 3. 为什么使用 LoRA？

LoRA 只训练模型中的少量低秩适配参数，而不是更新全部模型参数。这样可以降低显存占用和训练成本。

本项目第一版只在 Qwen2.5 的注意力投影层上添加 LoRA：

```python
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
```

---

## 低显存建议

如果出现显存不足，可以优先调整 Notebook 中的这些参数：

```python
max_length = 128
per_device_train_batch_size = 1
gradient_accumulation_steps = 4
```

建议顺序：

1. 先把 `max_length` 从 `256` 改成 `128`；
2. 再把 `per_device_train_batch_size` 改成 `1`；
3. 如果仍然不够，减少训练数据量或训练轮数。

---

## 输出结果

训练结束后，LoRA adapter 会保存到：

```text
output/qwen2.5-1.5b-toolcall-lora/
```

如果只保存 adapter，后续推理时需要同时加载：

```text
Qwen2.5-1.5B-Instruct base model + LoRA adapter
```

---

## 一些问题喵🐱

### 为什么不用 TRL SFTTrainer？

TRL `SFTTrainer` 能减少代码量，但会隐藏数据 tokenization 和 labels 构造细节。  
本项目是学习版，因此选择使用 `Transformers Trainer`，为了显式展示 SFT 微调中最关键的数据处理过程。

### 为什么用 `DataCollatorForSeq2Seq`？

这里不是在做 Seq2Seq 任务。  
使用它是为了方便地对 `input_ids / attention_mask / labels` 做动态 padding，并把 `labels` 的 padding 部分填成 `-100`。

---

## 参考

- Qwen/Qwen2.5-1.5B-Instruct: https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- PEFT: https://huggingface.co/docs/peft
- ModelScope: https://modelscope.cn
- SwanLab: https://github.com/SwanHubX/SwanLab
- glaive函数调用数据集中文版：[https://huggingface.co/datasets/llamafactory/glaive_toolcall_zh](https://huggingface.co/datasets/llamafactory/glaive_toolcall_zh)

## 致谢

本项目在学习和整理过程中参考了以下优秀开源项目：

- [Zeyi-Lin/LLM-Finetune](https://github.com/Zeyi-Lin/LLM-Finetune)

- [SwanHubX/glm4-finetune](https://github.com/SwanHubX/glm4-finetune/tree/main)

感谢以上作者和开源社区的分享。本项目在此基础上重新整理为一个面向初学者的 Qwen2.5-1.5B Tool Calling SFT 学习项目，重点展示数据转换、assistant-only labels 构造、PEFT/LoRA 训练和工具调用测试流程，并降低了显存需求，方便大家可以在自己的设备上微调模型喵🐱
