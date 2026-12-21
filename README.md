# HerbRank · 基于症状集合的中药 Top-5 推荐

给定一条记录的完整症状集合，从 805 味候选药材中选出 5 味。模型先用图网络和逐药门控网络生成候选排名，再用四头 Transformer 在前 20 名内学习分数修正。最终模型在课程平台的测试集上获得 **F1@5 = 0.193600**。

项目用于课程推荐算法实验。数据中的标签是历史处方记录，评价指标只衡量推荐集合与记录标签的重合程度。

## 实验结果

| 模型 | 平台 F1@5 |
| --- | ---: |
| 课程初始基线 | 0.174269 |
| 症状邻域排序对照 | 0.187615 |
| 课程更新基线 | 0.191837 |
| 第一阶段，集合图网络与逐药门控融合 | 0.192585 |
| **第二阶段，Top-20 Transformer 重排** | **0.193600** |

平台测得的绝对增益为 **0.001015**。重排改变了 6,753 条测试记录中的 939 条推荐集合，其中 926 条只替换了一味药。平台分数来自对应版本实际提交的回执。下文的离线实验采用训练集内的留出划分，两个口径分别报告。

## 准备环境

从仓库根目录运行。实验环境为 Linux / WSL 2、Python 3.12、PyTorch 2.6.0+cu124、RTX 4070 Ti SUPER 16 GB。已有匹配环境时可直接使用。

```bash
conda create -n herbrank python=3.12 pip -y
conda activate herbrank
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

上面的 PyTorch 安装命令对应 CUDA 12.4。其他平台请按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/) 选择匹配的构建。已有语义缓存时，两个训练入口都支持 `--device cpu`。重新生成缓存的脚本使用支持 BF16 的 NVIDIA GPU。

## 准备资源

仓库仅分发源代码和说明。请自行从课程提供的发布包取得原始数据与 BGE 名称向量，保持文件名、编号、顺序和编码一致。将文件放在以下位置。

```text
HerbRank/
├── data/
│   ├── items.csv               # item_id, herb_name
│   ├── symptoms.csv            # symptom_id, symptom_name
│   ├── user_features.csv       # user_id, symptom_ids
│   ├── train_interactions.csv  # user_id, item_id
│   └── test.csv                # user_id, symptom_ids
├── features/
│   ├── symptom_bge.npz         # 390 × 512
│   └── herb_bge.npz            # 805 × 512
└── experiments/deep_herb/semantic/
    ├── forward.pt              # 症状 → 药材的条件语言模型分数
    └── reverse.pt              # 药材 → 症状的条件语言模型分数
```

五个 CSV 使用 UTF-8，`symptom_ids` 为 JSON 整数数组。27,012 条训练记录组成 4,092 种不同症状集合。6,753 条测试记录组成 1,663 种集合。同一症状组的推荐可以复用，导出时每个测试 ID 仍占一行。

### 生成语义特征

如果已有与上述词表对齐的 `forward.pt` 和 `reverse.pt`，直接放入指定目录即可。否则先将 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) 的模型与分词器下载到 `models/Qwen3-4B/`。原实验的模型版本固定为 `1cfa9a7208912126459214e8b04321603b3df60c`。

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B', revision='1cfa9a7208912126459214e8b04321603b3df60c', local_dir='models/Qwen3-4B', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'])"
python -m experiments.deep_herb.semantics
```

模型准备完毕后，`semantics` 从本地加载 Qwen，仅使用症状词表和药材词表生成两份关联矩阵。已存在的缓存会跳过。更换词表或基础模型时，请另存旧缓存后重新生成。后续训练和推理直接读取缓存。

## 训练与预测

按顺序运行下面两条命令。首阶段使用默认输出路径，重排序器会从那里读取全量模型和预测，以便核对第一阶段结果。

```bash
python -m experiments.deep_herb.train --mode full
python -m experiments.deep_herb.rerank --mode full
```

| 目录 | 主要文件 | 用途 |
| --- | --- | --- |
| `result/deep_herb_full_2026/` | `model.pt`、`submission.csv` | 第一阶段模型与预测 |
| `result/deep_rerank_full_2026/` | `reranker.pt`、`report.json`、`submission.csv` | 重排权重、变化统计与最终预测 |

**最终提交文件为 `result/deep_rerank_full_2026/submission.csv`**，表头为 `user_id,item_ids`。训练入口会拒绝覆盖非空目录。更换初排模型时，需重新拟合与它匹配的重排序器。

### 从现有权重重新推理

完整重载需要原始数据、BGE 向量、相同的语义缓存，以及上一节的两份权重和第一阶段的 `submission.csv`。模型在推理时从训练数据重建图和统计特征，检查输入文件哈希、训练 ID 与词表。若只有第一阶段权重，可以先用 `train --predict` 生成初排 CSV，再将其与 `model.pt` 放在默认第一阶段目录。

```bash
python -m experiments.deep_herb.train --predict result/deep_herb_full_2026/model.pt --output-dir result/replay_stage1
python -m experiments.deep_herb.rerank --predict result/deep_rerank_full_2026/reranker.pt --output-dir result/replay_final
```

发布前在独立临时目录用原始权重完成两阶段重载。最终 6,753 条预测与提交文件逐字节相同。原提交文件 SHA-256 为 `9ae32f172d11e54c67e62cc7f4b02556332a7a19c4767d15cc6f3dcb45f243f9`。重新训练、重新生成语义缓存或更换硬件后，浮点舍入和近似并列分数可能改变个别预测。

## 方法

对第 $u$ 条记录，真实药材集合为 $G_u$，推荐集合为 $S_u$，固定 $|S_u|=5$。平台指标按记录平均：

$$
\operatorname{F1@5}=\frac{1}{N}\sum_{u=1}^{N}
\frac{2|S_u\cap G_u|}{5+|G_u|}.
$$

一味药在一条记录上的命中收益为 $2/(5+|G_u|)$。构造训练目标时保留同一组症状对应的各种完整处方及其出现次数。模型使用以下两阶段流程。

1. **生成初排。** 将名称向量与可学习的 ID 表示结合，在症状共现图、药材共现图和症状–药材二部图上传递信息。集合图网络用加权 BCE 学习全词表分数。逐药门控网络按候选药材聚合各症状证据，利用五折外预测目标训练列表排序。训练该分支时取 64 个候选，预测时取 128 个。三个初始化种子的多个检查点分别平均，按 80% 门控分数和 20% 图网络对数概率融合。
2. **重排 Top-20。** 将药材集合完全相同的处方分到同一折，用其余四折训练初排模型，生成折外候选。每味药使用 38 维特征，包含两路评分和分歧、药方支持度、药材共现关系及语义关联等。四头自注意力利用候选药材间的共现偏置，学习加到初排分数上的残差。三个种子各取五个检查点平均修正量，最终取前五名。同分按药材 ID 升序。

## 离线验证与消融

在确定重排强度后，使用以下两个种子重新划分训练记录，进行配对复核。每次运行先拟合折外重排序器，再在对应外层训练集上拟合第一阶段模型。

```bash
python -m experiments.deep_herb.rerank --mode recipe --seed 7123
python -m experiments.deep_herb.rerank --mode shift --seed 2231
python -m experiments.deep_herb.course_ablation
```

第三条命令运行症状邻域对照，生成或复用各折初排结果，核对两次初排的 ID 和推荐顺序，再复算重排得分及置信区间。结果保存在 `result/course_ablation/ablation.json`。若跳过前两条命令且没有现成的重排预测，脚本只输出对照、各分支和初排成绩。修改模型配置后请使用新的输出目录，避免复用旧的初排结果。

| 划分与验证记录数 | 邻域对照 | 图网络 | 逐药门控 | 融合初排 | Transformer 重排 | 重排增益 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 完整药方隔离，7123，5,410 条 | 0.229065 | 0.227373 | 0.229907 | 0.229462 | **0.230035** | +0.000573 |
| 症状分布偏移，2231，3,766 条 | 0.236977 | 0.235585 | 0.238117 | 0.238027 | **0.238647** | +0.000620 |

两次复核中，单独使用门控网络都略高于融合初排，加入重排后两次均达到表中最高分。重排增益按“重排后减融合初排”计算。按验证 ID 升序建立完整症状组，每组汇总记录数及两版 F1@5 差值之和。每次有放回抽取与原组数等量的组，以抽中组的差值总和除以其记录总数。两个划分各自从种子 203 开始，分 20 批、每批 200 次，共 4,000 次抽样，并取 2.5% 和 97.5% 分位点。

| 复核划分 | 重排增益的 95% 配对 Bootstrap 区间 |
| --- | ---: |
| 完整药方隔离 | [−0.000383, +0.001565] |
| 症状分布偏移 | [−0.000612, +0.001889] |

两个区间均包含零，离线结果尚不足以确认总体增益稳定。不同划分可能包含相同记录。

`recipe` 将相同药方整体留出。`shift` 进一步依据训练集和无标签测试集的症状频率比调节各药方的留出概率，用来评估分布变化下的表现。`random` 按原始记录随机留出 10%。若要另行比较第一阶段与症状邻域对照在八个开发划分上的表现，可运行 `python -m experiments.deep_herb.benchmark`。

## 代码入口

| 文件 | 职责 |
| --- | --- |
| [dataset.py](experiments/deep_herb/dataset.py)、[model.py](experiments/deep_herb/model.py) | 按折构图、候选特征、集合编码与逐药门控 |
| [semantics.py](experiments/deep_herb/semantics.py) | 双向语言模型关联缓存 |
| [train.py](experiments/deep_herb/train.py) | 第一阶段训练、分组评估、权重重载 |
| [rerank_features.py](experiments/deep_herb/rerank_features.py)、[rerank.py](experiments/deep_herb/rerank.py) | 折外候选、Transformer 训练与预测 |
| [course_ablation.py](experiments/deep_herb/course_ablation.py) | 最终两组消融、配对差值和按症状组重采样 |
| [benchmark.py](experiments/deep_herb/benchmark.py)、[neighborhood.py](neighborhood.py) | 选做的第一阶段对照实验 |
| [data.py](data.py)、[metrics.py](metrics.py)、[score_submission.py](score_submission.py) | 数据读取、提交校验与逐记录评分 |

集合建模参考 [Deep Sets](https://arxiv.org/abs/1703.06114)，多图设计参考 [SMGCN](https://arxiv.org/abs/2002.08575) 和 [LightGCN](https://arxiv.org/abs/2002.02126)。预计算名称向量由课程发布包提供，来源模型为 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)。数据格式、基础读取和评测逻辑沿用课程提供的代码。
