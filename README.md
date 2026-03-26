# LoRA 学习项目

`mini_transformer_lora/`
- 实现迷你 GPT-like Transformer（PyTorch）
- 在 Alpaca 格式数据上对比全量微调与 LoRA 微调

快速开始：

```bash
cd mini_transformer_lora
pip install -r requirements.txt
python scripts/run_experiment.py --dataset_path data/alpaca_sample.json --out_dir results
```

详细说明见：`mini_transformer_lora/README.md`

# Mini Transformer + LoRA 微调项目

这是一个从 0 开始的最小可复现项目，包含：

- 用 PyTorch 手写一个 GPT-like（Decoder-only）Transformer
- 在 Alpaca 指令数据格式上进行两条微调路线对比：
  - 全量微调（Full Fine-tuning）
  - LoRA 微调（仅训练低秩增量参数）
- 自动输出 loss 曲线图，用于在 GitHub README 中展示对比结果

## 1. 项目结构

```text
mini_transformer_lora/
├── data/
│   └── alpaca_sample.json            # 示例 Alpaca 格式数据
├── results/                          # 训练输出目录（metrics 与 loss 图）
├── scripts/
│   ├── prepare_alpaca_data.py        # 可选：下载并转换 Alpaca 数据
│   └── run_experiment.py             # 主实验脚本（Full FT vs LoRA）
├── src/
│   ├── data.py                       # 数据加载/格式化/tokenizer
│   ├── lora.py                       # LoRA 注入实现
│   ├── model.py                      # MiniGPT 模型实现
│   └── train_utils.py                # 训练与评估循环
├── requirements.txt
└── README.md
```

## 2. 环境准备

```bash
cd LORA_learn/mini_transformer_lora
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. 数据准备

### 方式 A：直接使用仓库内示例数据

默认脚本读取 `data/alpaca_sample.json`，可直接训练。

### 方式 B：下载 Alpaca 数据（可选）

```bash
pip install datasets
python scripts/prepare_alpaca_data.py --output data/alpaca_data.json --limit 5000
```

然后训练时指定：

```bash
python scripts/run_experiment.py --dataset_path data/alpaca_data.json
```

## 4. 运行对比实验（核心）

```bash
python scripts/run_experiment.py \
  --dataset_path data/alpaca_sample.json \
  --out_dir results \
  --steps 200 \
  --eval_interval 20 \
  --batch_size 16 \
  --block_size 128 \
  --n_layer 4 --n_head 4 --n_embd 128
```

脚本会自动做两次训练：

1. 全量微调（所有参数可训练）
2. LoRA 微调（默认注入 `q_proj`、`v_proj`）

并输出：

- `results/metrics.json`：每个 step 的 train/val loss、参数量统计
- `results/loss_curve_full_vs_lora.png`：loss 曲线对比图

## 5. README 中如何展示 loss 对比

在你的 GitHub 根 README 中加入：

```markdown
## Loss 曲线对比（Full FT vs LoRA）

![loss curve](./results/loss_curve_full_vs_lora.png)
```

并建议补充如下说明：

- LoRA 训练参数量显著少于全量微调
- 在相同步数下，LoRA 的收敛速度与最终效果取决于 rank、alpha、注入层和学习率
- 本项目主要用于教学演示和方法验证

## 6. 可调关键超参数

- 模型规模：`--n_layer --n_head --n_embd --block_size`
- 全量微调学习率：`--lr_full`
- LoRA 超参数：`--lora_rank --lora_alpha --lora_dropout --lr_lora`
- 训练设置：`--steps --eval_interval --batch_size`

## 7. 建议的 GitHub 展示重点

1. 在 README 放入项目结构图 + 一键运行命令
2. 展示 `loss_curve_full_vs_lora.png`
3. 给出参数量对比（`metrics.json` 中的 `full_trainable` vs `lora_trainable`）
4. 可额外加一段实验结论（LoRA 的效率优势与效果权衡）

---
如果你希望，我还可以继续帮你补：

- 训练后文本生成 demo（prompt -> response）
- 更标准的 tokenizer（BPE）替代字符级 tokenizer
- W&B / TensorBoard 日志接入
# mini_transformer_LoRA
# mini_transformer_LoRA
# mini_transformer_LoRA
