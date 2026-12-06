import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import BertTokenizerFast

from model import MineralPredictor


# ============================================================
# 一、参数设置
# 一次运行只执行EXPERIMENT指定的一组实验。
# ============================================================

# -------------------- 绝对路径 --------------------
LABEL_FILE = Path(
    r"data\train_spatial_leakage_removed.xlsx"
)  # 表A：训练样本的OID、row、col和label

REGION_FILE = Path(
    r"data\region_geochemical_text.xlsx"
)  # 表B：研究区中心及邻域的地化、文本输入

BERT_PATHS = {
    "bert-base-chinese": Path(
        r"pretrained_models\bert-base-chinese"
    ),  # 原始BERT模型
    "hubei-v1": Path(
        r"pretrained_models\hubei-v1"
    ),  # 第一个增量预训练模型
    "hubei-v2": Path(
        r"pretrained_models\hubei-v2"
    ),  # 第二个增量预训练模型
}

OUTPUT_ROOT = Path(
    r"outputs\training"
)  # 本次实验目录的保存位置

# -------------------- 本次实验 --------------------
EXPERIMENT = "spatial_geo"  # 本次实验名称，从下面的预设配置中选择   ⭐⭐⭐⭐⭐模型架构对比改
BERT_VARIANT = "hubei-v2"  # bert-base-chinese、hubei-v1或hubei-v2         ⭐⭐⭐语义编码模型改
SEED = 40  # 随机种子，控制数据划分及模型初始化

# branches表示最终参与融合的分支。
# spectral：谱域；spatial：空间域。
# geo：仅中心地化FT编码及池化；text：仅中心文本编码及池化。
# spectral_use_text：谱域是否使用文本交叉注意力。
# spatial_use_text：空间域是否使用文本相似度偏置。
EXPERIMENT_PRESETS = {
    "full": {
        "branches": ("spectral", "spatial"),
        "spectral_use_text": True,
        "spatial_use_text": True,
    },  # 完整双分支模型

    "spectral": {
        "branches": ("spectral",),
        "spectral_use_text": True,
        "spatial_use_text": False,
    },  # 纯谱域，保留中心文本交互

    "spatial": {
        "branches": ("spatial",),
        "spectral_use_text": False,
        "spatial_use_text": True,
    },  # 纯空间域，保留文本相似度偏置

    "geo": {
        "branches": ("geo",),
        "spectral_use_text": False,
        "spatial_use_text": False,
    },  # 纯地化，仅使用中心地化数据

    "text": {
        "branches": ("text",),
        "spectral_use_text": False,
        "spatial_use_text": False,
    },  # 纯文本，仅使用中心文本数据

    "spectral_geo": {
        "branches": ("spectral",),
        "spectral_use_text": False,
        "spatial_use_text": False,
    },  # 谱域关闭文本，保留FT及谱域元素自注意力 ⭐

    "spatial_geo": {
        "branches": ("spatial",),
        "spectral_use_text": False,
        "spatial_use_text": False,
    },  # 空间域关闭文本，仅使用地化邻域聚合  ⭐

    "spectral_spatial_geo": {
        "branches": ("spectral", "spatial"),
        "spectral_use_text": False,
        "spatial_use_text": False,
    },  # 双分支，完全关闭文本

    "spectral_text_spatial_geo": {
        "branches": ("spectral", "spatial"),
        "spectral_use_text": True,
        "spatial_use_text": False,
    },  # 双分支，仅谱域使用文本

    "spectral_geo_spatial_text": {
        "branches": ("spectral", "spatial"),
        "spectral_use_text": False,
        "spatial_use_text": True,
    },  # 双分支，仅空间域使用文本

    "geo_text": {
        "branches": ("geo", "text"),
        "spectral_use_text": False,
        "spatial_use_text": False,
    },  # 中心地化和文本分别编码，再门控拼接
}

# -------------------- 模型结构参数 --------------------
MODEL_PARAMETERS = {
    "num_elements": 39,  # 地化元素数量
    "dim": 128,  # 元素token、文本投影及各分支输出维数
    "num_heads": 4,  # 注意力头数，必须能整除dim
    "ft_layers": 2,  # FT-Transformer编码层数
    "spectral_layers": 1,  # 文本调制后的元素自注意力层数
    "ffn_ratio": 2,  # Transformer前馈网络隐藏维数相对于dim的倍数
    "dropout": 0.25,  # 任务网络dropout比例
    "pool_hidden_dim": 64,  # 注意力池化评分网络隐藏维数
    "gate_hidden_dim": 64,  # 门控网络隐藏维数
    "classifier_hidden_dim": 128,  # 两层MLP预测器隐藏维数
    "use_position_embedding": True,  # 是否使用固定9槽位的位置嵌入
    "text_bias_init": 0.5,  # 空间文本偏置系数alpha的初始值
    "use_fusion_gate": True,  # 是否使用分支独立门控
    "fusion_gate_type": "scalar",  # scalar为标量门控，vector为逐维门控
    "freeze_bert": False,  # 是否冻结全部BERT参数
    "bert_train_last_n": 4,  # 非冻结时，0表示全部微调，正整数表示仅最后N层
    "bert_gradient_checkpointing": False,  # 微调BERT时是否启用梯度检查点
}

MAX_TEXT_LENGTH = 128  # 文本最大token数量，包含特殊token
CACHE_FROZEN_BERT = True  # 冻结BERT时是否缓存最后一层输出
TEXT_CACHE_BATCH_SIZE = 16  # 构建BERT缓存时的批大小

# -------------------- 数据划分 --------------------
TEST_RATIO = 0.30  # 测试集比例，其余样本作为训练集

# -------------------- 训练超参数 --------------------
EPOCHS = 100  # 总训练轮数
STAGE1_EPOCHS = 1  # 第一阶段轮数
STAGE2_EPOCHS = 8  # 第二阶段轮数
STAGE3_EPOCHS = 10  # 第三阶段轮数，剩余轮数属于第四阶段
TASK_LEARNING_RATES = (1e-8, 5e-6, 1e-7, 1e-7)  # 四阶段任务网络学习率
BERT_LEARNING_RATES = (2e-8, 1e-6, 5e-7, 1e-7)  # 四阶段BERT微调学习率，仅在BERT参与训练时生效
TASK_WEIGHT_DECAY = 1e-4  # 任务网络AdamW权重衰减
BERT_WEIGHT_DECAY = 0.01  # BERT微调AdamW权重衰减
ADAM_BETAS = (0.9, 0.999)  # AdamW动量系数
BATCH_SIZE = 16  # 训练批大小
EVAL_BATCH_SIZE = 32  # 每轮训练集和测试集评价的批大小
GRADIENT_CLIP = 1.0  # 梯度范数裁剪上限
USE_CLASS_WEIGHT = False  # 是否按训练集负正样本比设置BCE权重
USE_AMP = True  # CUDA训练时是否使用混合精度
NUM_WORKERS = 0  # DataLoader进程数量，Windows默认使用0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 计算设备
CLASSIFICATION_THRESHOLD = 0.5  # acc、F1等分类指标使用的固定阈值

# -------------------- 日志与绘图 --------------------
PLOT_EVERY = 1  # 每隔多少轮更新统计曲线，最后一轮始终更新
FIGURE_DPI = 600  # PNG分辨率，同时保存矢量PDF
PRINT_EVERY_BATCHES = 20  # 每隔多少个训练批次记录一次进度

# row从下向上增加，col从左向右增加，中心槽位为索引4。
NEIGHBOR_OFFSETS = (
    (1, -1), (1, 0), (1, 1),       # 左上、上、右上
    (0, -1), (0, 0), (0, 1),       # 左、中心、右
    (-1, -1), (-1, 0), (-1, 1),    # 左下、下、右下
)


# ============================================================
# 二、数据集
# 表A仅提供OID、row、col、label。
# 中心和邻域的地化、文本输入全部从表B读取。
# ============================================================
class MineralDataset(Dataset):
    def __init__(self, labels, region):
        self.labels = labels.reset_index(drop=True)
        self.element_columns = region.columns[5:44].tolist()

        region_size = len(region)

        # 最后一行作为NoData占位，随后由邻域mask屏蔽。
        self.geo_bank = torch.zeros(
            region_size + 1, 39, dtype=torch.float32
        )
        self.geo_bank[:region_size] = torch.from_numpy(
            region[self.element_columns].to_numpy(dtype=np.float32)
        )

        descriptions = (
            region["DESCRIPTOR"].fillna("").astype(str).tolist()
        )

        # 文本编号0表示空文本。
        self.texts = [""] + list(dict.fromkeys(
            text for text in descriptions if text
        ))
        text_lookup = {
            text: index for index, text in enumerate(self.texts)
        }

        self.text_codes = torch.tensor(
            [text_lookup[text] for text in descriptions] + [0],
            dtype=torch.long,
        )

        coordinate_lookup = {
            (int(row), int(col)): index
            for index, (row, col) in enumerate(
                zip(region["row"], region["col"])
            )
        }

        center_lookup = {
            (int(oid), int(row), int(col)): index
            for index, (oid, row, col) in enumerate(
                zip(region["OID"], region["row"], region["col"])
            )
        }

        neighborhoods = []

        for oid, row, col in self.labels[
            ["OID", "row", "col"]
        ].itertuples(index=False, name=None):

            slots = [
                coordinate_lookup.get(
                    (row + dr, col + dc), region_size
                )
                for dr, dc in NEIGHBOR_OFFSETS
            ]

            # 使用OID、row、col共同定位中心。
            slots[4] = center_lookup[(oid, row, col)]
            neighborhoods.append(slots)

        self.neighbors = torch.tensor(
            neighborhoods, dtype=torch.long
        )
        self.neighbor_mask = self.neighbors.ne(region_size)
        self.targets = torch.tensor(
            self.labels["label"].to_numpy(),
            dtype=torch.float32,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        slots = self.neighbors[index]

        return {
            "geo": self.geo_bank[slots],
            "text_index": self.text_codes[slots],
            "neighbor_mask": self.neighbor_mask[index],
            "label": self.targets[index],
        }


def make_splits(labels):
    indices = np.arange(len(labels))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_RATIO,
        random_state=SEED,
        stratify=labels["label"].to_numpy(),
    )

    return {
        "train": train_indices,
        "test": test_indices,
    }


def make_loader(dataset, indices, batch_size, shuffle):
    generator = torch.Generator().manual_seed(SEED)

    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.startswith("cuda"),
        generator=generator,
        drop_last=False,
    )


def move_batch(batch, device):
    return {
        name: tensor.to(device, non_blocking=True)
        for name, tensor in batch.items()
    }


# ============================================================
# 三、文本token库和冻结BERT缓存
# 缓存768维BERT输出，128维投影仍在模型中实时训练。
# ============================================================
def prepare_text_bank(model, texts, bert_path, device):
    if not model.needs_text:
        return None

    tokenizer = BertTokenizerFast.from_pretrained(
        bert_path,
        local_files_only=True,
    )

    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_TEXT_LENGTH,
        return_tensors="pt",
        return_special_tokens_mask=True,
    )

    bank = {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": encoded["attention_mask"].to(device),
        "content_mask": (
            encoded["attention_mask"].bool()
            & ~encoded["special_tokens_mask"].bool()
        ).to(device),
    }

    if model.config["freeze_bert"] and CACHE_FROZEN_BERT:
        model.text_encoder.bert.eval()
        hidden_states = []

        with torch.no_grad():
            for start in range(0, len(texts), TEXT_CACHE_BATCH_SIZE):
                end = start + TEXT_CACHE_BATCH_SIZE

                hidden = model.text_encoder.bert(
                    input_ids=bank["input_ids"][start:end],
                    attention_mask=bank["attention_mask"][start:end],
                ).last_hidden_state

                hidden_states.append(hidden.cpu())

        bank["hidden_state"] = torch.cat(hidden_states).to(device)

    return bank


# ============================================================
# 四、随机种子、日志、优化器和四阶段学习率
# ============================================================
def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_logger(log_file, name):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handlers = [
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(),
    ]

    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def build_optimizer(model):
    task_parameters = []
    bert_parameters = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if name.startswith("text_encoder.bert."):
            bert_parameters.append(parameter)
        else:
            task_parameters.append(parameter)

    groups = [{
        "params": task_parameters,
        "name": "task",
        "lr": TASK_LEARNING_RATES[0],
        "weight_decay": TASK_WEIGHT_DECAY,
    }]

    if bert_parameters:
        groups.append({
            "params": bert_parameters,
            "name": "bert",
            "lr": BERT_LEARNING_RATES[0],
            "weight_decay": BERT_WEIGHT_DECAY,
        })

    return torch.optim.AdamW(groups, betas=ADAM_BETAS)


def set_learning_rate(optimizer, epoch):
    if epoch <= STAGE1_EPOCHS:
        stage_index = 0
    elif epoch <= STAGE1_EPOCHS + STAGE2_EPOCHS:
        stage_index = 1
    elif epoch <= STAGE1_EPOCHS + STAGE2_EPOCHS + STAGE3_EPOCHS:
        stage_index = 2
    else:
        stage_index = 3

    rates = {"task": 0.0, "bert": 0.0}

    for group in optimizer.param_groups:
        sequence = (
            BERT_LEARNING_RATES
            if group["name"] == "bert"
            else TASK_LEARNING_RATES
        )

        group["lr"] = sequence[stage_index]
        rates[group["name"]] = group["lr"]

    return stage_index + 1, rates


# ============================================================
# 五、指标计算、单轮训练和每轮评价
# ============================================================
def classification_metrics(targets, probabilities, loss):
    predicted = (
        probabilities >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        targets, predicted, labels=[0, 1]
    ).ravel()

    return {
        "loss": float(loss),
        "acc": float(accuracy_score(targets, predicted)),
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "ap": float(
            average_precision_score(targets, probabilities)
        ),
        "balanced_acc": float(
            balanced_accuracy_score(targets, predicted)
        ),
        "precision": float(
            precision_score(targets, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(targets, predicted, zero_division=0)
        ),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(
            f1_score(targets, predicted, zero_division=0)
        ),
        "mcc": float(
            matthews_corrcoef(targets, predicted)
        ),
        "brier": float(
            brier_score_loss(targets, probabilities)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train_epoch(
    model,
    loader,
    bank,
    criterion,
    optimizer,
    scaler,
    device,
    logger,
):
    model.train()
    total_loss = 0.0
    amp_enabled = USE_AMP and device.type == "cuda"

    for step, cpu_batch in enumerate(loader, start=1):
        batch = move_batch(cpu_batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(batch, bank)["logits"]
            loss = criterion(logits, batch["label"])

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), GRADIENT_CLIP
        )

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * len(batch["label"])

        if (
            PRINT_EVERY_BATCHES
            and step % PRINT_EVERY_BATCHES == 0
        ):
            logger.info(
                "batch=%d/%d | batch_loss=%.6f",
                step,
                len(loader),
                loss.item(),
            )

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, bank, criterion, device):
    model.eval()

    total_loss = 0.0
    probabilities = []
    targets = []

    # 每轮评价使用FP32，并关闭dropout。
    for cpu_batch in loader:
        batch = move_batch(cpu_batch, device)
        logits = model(batch, bank)["logits"]

        total_loss += (
            criterion(logits, batch["label"]).item()
            * len(batch["label"])
        )

        probabilities.append(
            logits.sigmoid().cpu().numpy()
        )
        targets.append(
            batch["label"].cpu().numpy()
        )

    probabilities = np.concatenate(probabilities)
    targets = np.concatenate(targets).astype(int)

    metrics = classification_metrics(
        targets,
        probabilities,
        total_loss / len(loader.dataset),
    )

    return metrics, targets, probabilities


# ============================================================
# 六、统计曲线绘制与保存
# 保存原始未平滑曲线，输出PNG和矢量PDF。
# 每轮ROC和PR曲线的坐标、阈值另存CSV。
# ============================================================
def configure_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "axes.linewidth": 0.8,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    })


def save_figure(figure, path):
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(
        path.with_suffix(".png"),
        dpi=FIGURE_DPI,
    )
    plt.close(figure)


def plot_training_history(history, result_dir):
    frame = pd.DataFrame(history)

    panels = [
        ("loss", "Loss", "Loss"),
        ("acc", "Accuracy", "Accuracy"),
        ("precision", "Precision", "Precision"),
        ("recall", "Recall", "Recall"),
        ("roc_auc", "ROC-AUC", "ROC-AUC"),
        ("ap", "PR-AUC", "PR-AUC"),
    ]

    colors = {
        "train": "#1f77b4",
        "test": "#ff7f0e",
    }

    for metric, title, ylabel in panels:
        figure, axis = plt.subplots(
            figsize=(6, 4.2),
            constrained_layout=True,
        )

        for split in ("train", "test"):
            axis.plot(
                frame["epoch"],
                frame[f"{split}_{metric}"],
                color=colors[split],
                label=split.capitalize(),
            )

        axis.set(
            xlabel="Epoch",
            ylabel=ylabel,
            title=title,
        )

        values = frame[[f"train_{metric}", f"test_{metric}"]].to_numpy()
        values = values[np.isfinite(values)]
        if metric == "loss":
            value_range = max(float(np.ptp(values)), 1e-6)
            lower = max(0.0, float(values.min()) - 0.08 * value_range)
            upper = float(values.max()) + 0.08 * value_range
        else:
            value_min = float(values.min())
            value_max = float(values.max())
            padding = max(0.02, 0.08 * max(value_max - value_min, 1e-6))
            lower = max(0.0, value_min - padding)
            upper = min(1.0, value_max + padding)
            if upper - lower < 0.08:
                center = (lower + upper) / 2
                lower = max(0.0, center - 0.04)
                upper = min(1.0, center + 0.04)
        axis.set_ylim(lower, upper)

        axis.set_xlim(frame["epoch"].min() - 0.5, frame["epoch"].max() + 0.5)
        axis.grid(alpha=0.22, linewidth=0.55)
        axis.legend(loc="upper right" if metric == "loss" else "lower right")

        save_figure(
            figure,
            result_dir / f"training_{metric}",
        )


def save_epoch_curve_data(
    targets,
    probabilities,
    epoch,
    result_dir,
):
    fpr, tpr, roc_thresholds = roc_curve(
        targets, probabilities
    )

    precision, recall, pr_thresholds = precision_recall_curve(
        targets, probabilities
    )

    frames = {
        "test_roc_history.csv": pd.DataFrame({
            "epoch": epoch,
            "fpr": fpr,
            "tpr": tpr,
            "threshold": roc_thresholds,
        }),

        "test_pr_history.csv": pd.DataFrame({
            "epoch": epoch,
            "recall": recall,
            "precision": precision,
            "threshold": np.r_[pr_thresholds, np.nan],
        }),
    }

    for filename, frame in frames.items():
        path = result_dir / filename

        frame.to_csv(
            path,
            mode="a",
            header=not path.exists(),
            index=False,
        )


def plot_best_test(
    targets,
    probabilities,
    epoch,
    metrics,
    result_dir,
):
    # 使用当前轮已计算的测试结果，不再次执行模型。
    fpr, tpr, _ = roc_curve(
        targets, probabilities
    )
    precision, recall, _ = precision_recall_curve(
        targets, probabilities
    )

    figure, axis = plt.subplots(
        figsize=(6, 4.2),
        constrained_layout=True,
    )

    axis.plot(
        fpr,
        tpr,
        color="#2166AC",
        label=f"AUC = {metrics['roc_auc']:.4f}",
    )
    axis.plot(
        [0, 1],
        [0, 1],
        "--",
        color="0.6",
        linewidth=0.9,
    )
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC",
    )

    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.legend(loc="lower left")
    axis.grid(alpha=0.18, linewidth=0.5)
    figure.suptitle(
        f"Best model: epoch {epoch}, "
        f"Accuracy {metrics['acc']:.4f}"
    )

    save_figure(
        figure,
        result_dir / "best_test_roc",
    )

    figure, axis = plt.subplots(
        figsize=(6, 4.2),
        constrained_layout=True,
    )

    axis.step(
        recall,
        precision,
        where="post",
        color="#D6604D",
        label=f"AP = {metrics['ap']:.4f}",
    )
    axis.axhline(
        targets.mean(),
        linestyle="--",
        color="0.6",
        linewidth=0.9,
    )
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision–recall",
    )

    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.legend(loc="lower left")
    axis.grid(alpha=0.18, linewidth=0.5)

    figure.suptitle(
        f"Best model: epoch {epoch}, "
        f"Accuracy {metrics['acc']:.4f}"
    )

    save_figure(
        figure,
        result_dir / "best_test_pr",
    )

    predicted = (
        probabilities >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    matrix = confusion_matrix(
        targets,
        predicted,
        labels=[0, 1],
    )

    figure, axis = plt.subplots(
        figsize=(4.5, 4),
        constrained_layout=True,
    )

    image = axis.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
    )

    for row in range(2):
        for col in range(2):
            text_color = (
                "white"
                if matrix[row, col] > matrix.max() / 2
                else "black"
            )

            axis.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color=text_color,
            )

    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["0", "1"],
        yticklabels=["0", "1"],
        xlabel="Predicted label",
        ylabel="Observed label",
        title=f"Best model: epoch {epoch}",
    )

    figure.colorbar(
        image,
        ax=axis,
        fraction=0.046,
        pad=0.04,
    )

    save_figure(
        figure,
        result_dir / "best_test_confusion",
    )


# ============================================================
# 七、实验目录命名
# 目录包含模块、数据、BERT、冻结状态、epoch和随机种子。
# 训练完成后在目录名中加入最佳测试acc。
# ============================================================
def make_experiment_tag(config):
    modules = "+".join(config["branches"])

    uses_geo = any(
        name in config["branches"]
        for name in ("spectral", "spatial", "geo")
    )

    uses_text = (
        "text" in config["branches"]
        or (
            "spectral" in config["branches"]
            and config["spectral_use_text"]
        )
        or (
            "spatial" in config["branches"]
            and config["spatial_use_text"]
        )
    )

    data_names = []

    if uses_geo:
        data_names.append("geo")

    if uses_text:
        data_names.append("text")

    data_tag = "+".join(data_names)

    if uses_text:
        bert_tag = (
            f"{BERT_VARIANT}"
            f"_freeze{int(config['freeze_bert'])}"
        )
    else:
        bert_tag = "noBERT"

    return (
        f"{EXPERIMENT}"
        f"_mod-{modules}"
        f"_data-{data_tag}"
        f"_{bert_tag}"
        f"_ep{EPOCHS}"
        f"_seed{SEED}"
    )


# ============================================================
# 八、训练入口
# 单次运行一组实验，仅训练集/测试集两种划分。
# 每轮保存完整模型，最佳模型额外保存为best.pt。
# ============================================================
def main():
    set_seed()
    configure_plot_style()

    device = torch.device(DEVICE)

    # -------------------- 读取表A和表B --------------------
    labels = pd.read_excel(
        LABEL_FILE,
        sheet_name="Sheet1",
        usecols=["OID", "row", "col", "label"],
    )

    region = pd.read_excel(
        REGION_FILE,
        sheet_name="Sheet1",
    )

    labels[["OID", "row", "col", "label"]] = labels[
        ["OID", "row", "col", "label"]
    ].astype(np.int64)

    region[["OID", "row", "col"]] = region[
        ["OID", "row", "col"]
    ].astype(np.int64)

    dataset = MineralDataset(labels, region)
    split_indices = make_splits(labels)

    # -------------------- 本次模型配置 --------------------
    model_config = {
        **MODEL_PARAMETERS,
        **EXPERIMENT_PRESETS[EXPERIMENT],
        "bert_path": str(BERT_PATHS[BERT_VARIANT]),
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    experiment_tag = make_experiment_tag(model_config)

    run_dir = OUTPUT_ROOT / (
        f"{experiment_tag}_running_{timestamp}"
    )
    model_dir = run_dir / "model"
    result_dir = run_dir / "result"

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    logger = make_logger(
        result_dir / "training.log",
        f"mineral_training_{timestamp}",
    )

    # -------------------- 保存样本划分 --------------------
    split_table = labels.copy()
    split_table["split"] = ""

    for split, indices in split_indices.items():
        split_table.loc[indices, "split"] = split

    split_table.to_csv(
        result_dir / "sample_splits.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 梯度更新使用随机顺序的训练集。
    train_loader = make_loader(
        dataset,
        split_indices["train"],
        BATCH_SIZE,
        shuffle=True,
    )

    # 每轮指标统计使用固定顺序，并关闭dropout。
    train_eval_loader = make_loader(
        dataset,
        split_indices["train"],
        EVAL_BATCH_SIZE,
        shuffle=False,
    )

    test_loader = make_loader(
        dataset,
        split_indices["test"],
        EVAL_BATCH_SIZE,
        shuffle=False,
    )

    # -------------------- 模型及文本库 --------------------
    model = MineralPredictor(model_config).to(device)

    bank = prepare_text_bank(
        model,
        dataset.texts,
        model_config["bert_path"],
        device,
    )

    training_labels = dataset.targets[
        split_indices["train"]
    ]

    if USE_CLASS_WEIGHT:
        pos_weight = (
            float((training_labels == 0).sum())
            / float((training_labels == 1).sum())
        )
    else:
        pos_weight = 1.0

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            pos_weight,
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = build_optimizer(model)

    scaler = torch.cuda.amp.GradScaler(
        enabled=USE_AMP and device.type == "cuda"
    )

    # -------------------- 保存完整配置 --------------------
    run_config = {
        "experiment": EXPERIMENT,
        "bert_variant": (
            BERT_VARIANT if model.needs_text else None
        ),
        "seed": SEED,
        "model": model_config,
        "label_file": str(LABEL_FILE),
        "region_file": str(REGION_FILE),
        "output_root": str(OUTPUT_ROOT),
        "element_columns": dataset.element_columns,
        "neighbor_offsets": NEIGHBOR_OFFSETS,
        "max_text_length": MAX_TEXT_LENGTH,
        "cache_frozen_bert": CACHE_FROZEN_BERT,
        "text_cache_batch_size": TEXT_CACHE_BATCH_SIZE,
        "epochs": EPOCHS,
        "stage1_epochs": STAGE1_EPOCHS,
        "stage2_epochs": STAGE2_EPOCHS,
        "stage3_epochs": STAGE3_EPOCHS,
        "stage4_epochs": max(
            0,
            EPOCHS - STAGE1_EPOCHS - STAGE2_EPOCHS - STAGE3_EPOCHS,
        ),
        "task_learning_rates": TASK_LEARNING_RATES,
        "bert_learning_rates": BERT_LEARNING_RATES,
        "task_weight_decay": TASK_WEIGHT_DECAY,
        "bert_weight_decay": BERT_WEIGHT_DECAY,
        "adam_betas": ADAM_BETAS,
        "batch_size": BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_clip": GRADIENT_CLIP,
        "use_class_weight": USE_CLASS_WEIGHT,
        "pos_weight": pos_weight,
        "use_amp": USE_AMP,
        "test_ratio": TEST_RATIO,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "selection_metric": "test_acc",
        "selection_tiebreaker": "lower_test_loss",
        "split_counts": {
            split: len(indices)
            for split, indices in split_indices.items()
        },
        "device": str(device),
        "total_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }

    with open(
        result_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            run_config,
            file,
            ensure_ascii=False,
            indent=2,
        )

    logger.info(
        "experiment=%s | BERT=%s | seed=%d | device=%s",
        EXPERIMENT,
        run_config["bert_variant"],
        SEED,
        device,
    )

    logger.info(
        "label_file=%s",
        LABEL_FILE,
    )
    logger.info(
        "region_file=%s",
        REGION_FILE,
    )
    logger.info(
        "train=%d | test=%d | trainable_parameters=%d",
        len(split_indices["train"]),
        len(split_indices["test"]),
        run_config["trainable_parameters"],
    )

    # -------------------- 训练循环 --------------------
    history = []
    best_key = (-float("inf"), -float("inf"))
    best_record = None
    training_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()

        stage, learning_rates = set_learning_rate(
            optimizer,
            epoch,
        )

        logger.info(
            "epoch=%d/%d | stage=%d | lr_task=%.3e | lr_bert=%.3e",
            epoch,
            EPOCHS,
            stage,
            learning_rates["task"],
            learning_rates["bert"],
        )

        optimization_loss = train_epoch(
            model,
            train_loader,
            bank,
            criterion,
            optimizer,
            scaler,
            device,
            logger,
        )

        train_metrics, _, _ = evaluate(
            model,
            train_eval_loader,
            bank,
            criterion,
            device,
        )

        test_metrics, test_targets, test_probabilities = evaluate(
            model,
            test_loader,
            bank,
            criterion,
            device,
        )

        # 测试acc更高则更新最佳模型。
        # acc相同时，选择测试损失更低的一轮。
        selection_key = (
            test_metrics["acc"],
            -test_metrics["loss"],
        )
        is_best = selection_key > best_key

        if is_best:
            best_key = selection_key
            best_record = {
                "epoch": epoch,
                "train_metrics": train_metrics.copy(),
                "test_metrics": test_metrics.copy(),
            }

        text_bias_alpha = (
            float(model.spatial.alpha.detach().cpu())
            if model.spatial_text
            else None
        )

        history.append({
            "epoch": epoch,
            "stage": stage,
            "lr_task": learning_rates["task"],
            "lr_bert": learning_rates["bert"],
            "optimization_loss": optimization_loss,
            "train_eval_seconds": (
                time.perf_counter() - epoch_start
            ),
            "text_bias_alpha": text_bias_alpha,
            "is_best": is_best,
            **{
                f"train_{name}": value
                for name, value in train_metrics.items()
            },
            **{
                f"test_{name}": value
                for name, value in test_metrics.items()
            },
        })

        pd.DataFrame(history).to_csv(
            result_dir / "history.csv",
            index=False,
        )

        logger.info(
            "train: %s",
            " | ".join(
                f"{name}={value:.5f}"
                for name, value in train_metrics.items()
            ),
        )

        logger.info(
            "test: %s",
            " | ".join(
                f"{name}={value:.5f}"
                for name, value in test_metrics.items()
            ),
        )

        # -------------------- 每轮保存完整模型 --------------------
        # 包含BERT完整权重，不依赖共享权重文件。
        checkpoint = {
            "epoch": epoch,
            "model_config": model_config,
            "model_state": {
                name: tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
            },
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "best_record": best_record,
            "run_config": run_config,
            "split_indices": split_indices,
        }

        torch.save(
            checkpoint,
            model_dir / f"epoch_{epoch:03d}.pt",
        )

        # -------------------- 最佳模型单独保存 --------------------
        if is_best:
            torch.save(
                checkpoint,
                model_dir / "best.pt",
            )

            logger.info(
                "best_updated | epoch=%d | test_acc=%.6f | test_loss=%.6f",
                epoch,
                test_metrics["acc"],
                test_metrics["loss"],
            )

            pd.DataFrame({
                "train": train_metrics,
                "test": test_metrics,
            }).T.to_csv(
                result_dir / "best_metrics.csv",
                index_label="split",
            )

            with open(
                result_dir / "best_model.json",
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    {
                        "best_epoch": epoch,
                        "best_test_acc": test_metrics["acc"],
                        "checkpoint": "model/best.pt",
                        "train_metrics": train_metrics,
                        "test_metrics": test_metrics,
                    },
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

            plot_best_test(
                test_targets,
                test_probabilities,
                epoch,
                test_metrics,
                result_dir,
            )

        del checkpoint

        # -------------------- 保存当轮曲线 --------------------
        save_epoch_curve_data(
            test_targets,
            test_probabilities,
            epoch,
            result_dir,
        )

        if epoch % PLOT_EVERY == 0 or epoch == EPOCHS:
            plot_training_history(
                history,
                result_dir,
            )

    # ========================================================
    # 训练结束：仅整理记录和目录。
    # 不重新评价最佳模型，不执行研究区推理。
    # ========================================================
    best_acc = best_record["test_metrics"]["acc"]

    final_name = (
        f"{experiment_tag}"
        f"_bestAcc{best_acc:.4f}"
        f"_{timestamp}"
    )
    final_dir = OUTPUT_ROOT / final_name

    summary = {
        "experiment_directory": final_name,
        "experiment": EXPERIMENT,
        "total_epochs": EPOCHS,
        "best_epoch": best_record["epoch"],
        "best_test_acc": best_acc,
        "best_model": "model/best.pt",
        "best_train_metrics": best_record["train_metrics"],
        "best_test_metrics": best_record["test_metrics"],
        "total_seconds": (
            time.perf_counter() - training_start
        ),
    }

    with open(
        result_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    logger.info(
        "finished | best_epoch=%d | best_test_acc=%.6f",
        best_record["epoch"],
        best_acc,
    )
    logger.info(
        "output_directory=%s",
        final_dir,
    )

    # Windows重命名目录前关闭日志文件句柄。
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    run_dir.rename(final_dir)

    print(f"训练完成，结果目录：{final_dir}")


if __name__ == "__main__":
    main()
