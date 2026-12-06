"""全研究区推理：修改下方参数后，运行 python train/inference.py。"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizerFast

if __package__:
    from .model import MineralPredictor
else:
    from model import MineralPredictor


# ============================================================
# 一、可调参数
# 模块名称与train.py的EXPERIMENT一致；切换时同时填写对应训练权重。
# 推理直接恢复checkpoint中的结构参数，不重新初始化或裁剪分类器。
# ============================================================
MODULE_NAME = "spatial_geo"  # ⭐⭐⭐⭐⭐模型架构对比改

# 固定使用这个模型文件，不自动搜索best.pt或选择最新实验。⭐⭐⭐⭐⭐模型路径改
CHECKPOINT_PATH = Path(
  r"checkpoints\best.pt"
)

# 使用当前项目中研究区总样本数据
REGION_FILE = Path(
    r"data\region_geochemical_text.xlsx"
)
SHEET_NAME = "Sheet1"
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "inference"

BATCH_SIZE = 32
NUM_WORKERS = 0  # Windows默认0。
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = False  # 默认FP32，与train.py的evaluate一致；CUDA可改True。
CACHE_BERT = True  # 用已加载的最终BERT权重缓存文本；缓存放在CPU节省显存。
TEXT_CACHE_BATCH_SIZE = 16
PRINT_EVERY_BATCHES = 20

# BERT权重包含在checkpoint中。此路径仅覆盖初始化所需的本地BERT目录
# （config、tokenizer等）；None沿用checkpoint的bert_path。
BERT_PATH_OVERRIDE = None

# (参与融合的分支, 谱域是否使用文本, 空间域是否使用文本)。
MODULE_PRESETS = {
    "full": (("spectral", "spatial"), True, True),
    "spectral": (("spectral",), True, False),
    "spatial": (("spatial",), False, True),
    "geo": (("geo",), False, False),
    "text": (("text",), False, False),
    "spectral_geo": (("spectral",), False, False),
    "spatial_geo": (("spatial",), False, False),
    "spectral_spatial_geo": (("spectral", "spatial"), False, False),
    "spectral_text_spatial_geo": (("spectral", "spatial"), True, False),
    "spectral_geo_spatial_text": (("spectral", "spatial"), False, True),
    "geo_text": (("geo", "text"), False, False),
}


def validate_module(config, module_name):
    if module_name not in MODULE_PRESETS:
        raise ValueError(
            f"未知模块 {module_name!r}，可选：{', '.join(MODULE_PRESETS)}"
        )
    branches, spectral_text, spatial_text = MODULE_PRESETS[module_name]
    actual = (
        tuple(config["branches"]),
        "spectral" in config["branches"] and config["spectral_use_text"],
        "spatial" in config["branches"] and config["spatial_use_text"],
    )
    if actual != (branches, spectral_text, spatial_text):
        raise ValueError(
            f"MODULE_NAME={module_name!r} 与checkpoint结构 {actual} 不匹配。"
            "请将CHECKPOINT_PATH改为该模块训练得到的权重；"
            "不能直接将完整模型的权重作为另一种模块的模型使用。"
        )


def load_model(checkpoint_path, module_name, device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"模型文件不存在：{checkpoint_path}")

    # train.py保存了含NumPy划分索引的完整checkpoint，只读取自己训练的文件。
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    required = {"model_config", "model_state", "run_config"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("需要train.py保存的完整checkpoint，缺少模型或运行配置。")

    config = dict(checkpoint["model_config"])
    validate_module(config, module_name)
    if BERT_PATH_OVERRIDE is not None:
        config["bert_path"] = str(BERT_PATH_OVERRIDE)

    # 先在CPU严格恢复所有权重，包括BERT；之后才构建文本缓存。
    model = MineralPredictor(config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    model.requires_grad_(False)
    metadata = {
        "epoch": checkpoint.get("epoch"),
        "test_metrics": checkpoint.get("test_metrics"),
        "run_config": checkpoint["run_config"],
    }
    return model, metadata


# ============================================================
# 二、无标签研究区数据集
# 每一行都是待预测中心；输入已标准化，不再拟合或应用RobustScaler。
# 元素按checkpoint的列名重排，邻域按训练时的顺序构建。
# ============================================================
class RegionDataset(Dataset):
    def __init__(self, region, model, run_config):
        if region.empty:
            raise ValueError("研究区工作表为空。")
        self.size = len(region)
        required = ["OID", "row", "col"]
        self.element_columns = []
        if model.needs_geo:
            self.element_columns = list(run_config["element_columns"])
            if (
                len(self.element_columns) != model.config["num_elements"]
                or len(set(self.element_columns)) != len(self.element_columns)
            ):
                raise ValueError("checkpoint的元素列数量或唯一性与模型不一致。")
            required.extend(self.element_columns)
        if model.needs_text:
            required.append("DESCRIPTOR")
        missing = [name for name in required if name not in region.columns]
        if missing:
            raise ValueError(f"研究区缺少必需列：{missing}")

        coordinates = region[["OID", "row", "col"]].apply(
            pd.to_numeric, errors="raise"
        )
        values = coordinates.to_numpy(dtype=np.float64)
        if (
            not np.isfinite(values).all()
            or not np.equal(values, np.floor(values)).all()
            or (np.abs(values) >= 2**63).any()
        ):
            raise ValueError("OID、row、col必须是有效的int64整数，不能含空值。")
        coordinates = coordinates.astype(np.int64)
        if coordinates.duplicated(["row", "col"]).any():
            raise ValueError("研究区存在重复的(row, col)，无法唯一确定邻域。")
        if coordinates["OID"].duplicated().any():
            raise ValueError("研究区存在重复OID，无法唯一对应推理结果。")

        # 最后一行表示研究区边界外的NoData，其内容由neighbor_mask屏蔽。
        self.geo_bank = None
        if model.needs_geo:
            geo = region[self.element_columns].to_numpy(dtype=np.float32)
            if not np.isfinite(geo).all():
                row, element = np.argwhere(~np.isfinite(geo))[0]
                raise ValueError(
                    f"Excel第{row + 2}行、{self.element_columns[element]}列"
                    "存在NaN/Inf；请先处理缺失地化值。"
                )
            self.geo_bank = torch.zeros(
                self.size + 1, len(self.element_columns), dtype=torch.float32
            )
            self.geo_bank[:self.size] = torch.from_numpy(geo)

        self.texts = [""]
        self.text_codes = torch.zeros(self.size + 1, dtype=torch.long)
        if model.needs_text:
            descriptions = region["DESCRIPTOR"].fillna("").astype(str).tolist()
            self.texts += list(dict.fromkeys(text for text in descriptions if text))
            lookup = {text: index for index, text in enumerate(self.texts)}
            self.text_codes[:self.size] = torch.tensor(
                [lookup[text] for text in descriptions], dtype=torch.long
            )

        offsets = tuple(tuple(offset) for offset in run_config["neighbor_offsets"])
        if len(offsets) != 9 or offsets[4] != (0, 0) or len(set(offsets)) != 9:
            raise ValueError("checkpoint的邻域配置必须包含9个唯一槽位，中心索引为4。")
        rows = coordinates["row"].tolist()
        cols = coordinates["col"].tolist()
        lookup = {(row, col): i for i, (row, col) in enumerate(zip(rows, cols))}
        self.neighbors = torch.tensor([
            [lookup.get((row + dr, col + dc), self.size) for dr, dc in offsets]
            for row, col in zip(rows, cols)
        ], dtype=torch.long)
        self.neighbor_mask = self.neighbors.ne(self.size)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        slots = self.neighbors[index]
        batch = {
            "text_index": self.text_codes[slots],
            "neighbor_mask": self.neighbor_mask[index],
        }
        if self.geo_bank is not None:
            batch["geo"] = self.geo_bank[slots]
        return batch


# ============================================================
# 三、文本库
# 空文本编号保持为0；排除padding/[CLS]/[SEP]的方式与训练完全相同。
# ============================================================
@torch.inference_mode()
def prepare_text_bank(model, texts, max_length, device):
    if not model.needs_text:
        return None
    tokenizer = BertTokenizerFast.from_pretrained(
        model.config["bert_path"], local_files_only=True
    )
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        return_special_tokens_mask=True,
    )
    bank = {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "content_mask": (
            encoded["attention_mask"].bool()
            & ~encoded["special_tokens_mask"].bool()
        ),
    }
    if CACHE_BERT:
        bert = model.text_encoder.bert
        bank["hidden_state"] = torch.empty(
            len(texts), max_length, bert.config.hidden_size, dtype=torch.float32
        )
        for start in range(0, len(texts), TEXT_CACHE_BATCH_SIZE):
            end = min(start + TEXT_CACHE_BATCH_SIZE, len(texts))
            hidden = bert(
                input_ids=bank["input_ids"][start:end].to(device),
                attention_mask=bank["attention_mask"][start:end].to(device),
            ).last_hidden_state
            bank["hidden_state"][start:end] = hidden.cpu()
            print(f"BERT文本缓存：{end}/{len(texts)}", flush=True)
    return bank


def move_batch(cpu_batch, bank, model, device):
    batch = {name: value.to(device) for name, value in cpu_batch.items()}
    if bank is None:
        return batch, None

    codes = cpu_batch["text_index"]
    selected = codes if model.spatial_text else codes[:, 4:5]
    # 必须预留本地编号0给空文本，避免将第一个非空文本误判为空文本。
    unique, inverse = torch.unique(
        torch.cat([codes.new_zeros(1), selected.reshape(-1)]),
        sorted=True, return_inverse=True,
    )
    local_codes = inverse[1:].reshape(selected.shape)
    batch["text_index"] = torch.zeros_like(batch["text_index"])
    if model.spatial_text:
        batch["text_index"] = local_codes.to(device)
    else:
        batch["text_index"][:, 4:5] = local_codes.to(device)
    local_bank = {name: value[unique].to(device) for name, value in bank.items()}
    return batch, local_bank


@torch.inference_mode()
def predict(model, dataset, bank, device):
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False,
        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
    )
    model.eval()
    probabilities = np.empty(len(dataset), dtype=np.float32)
    position = 0
    start = time.perf_counter()
    for step, cpu_batch in enumerate(loader, start=1):
        batch, local_bank = move_batch(cpu_batch, bank, model, device)
        with torch.autocast(
            device_type=device.type, enabled=USE_AMP and device.type == "cuda"
        ):
            logits = model(batch, local_bank)["logits"]
        if not torch.isfinite(logits).all():
            raise ValueError(f"第{step}批输出含NaN/Inf，已停止保存结果。")
        # label=1代表矿点；直接输出其连续概率，不做阈值分类。
        scores = logits.float().sigmoid().cpu().numpy()
        probabilities[position:position + len(scores)] = scores
        position += len(scores)
        if step == 1 or step % PRINT_EVERY_BATCHES == 0 or step == len(loader):
            elapsed = time.perf_counter() - start
            print(
                f"推理：{position}/{len(dataset)} | 批次 {step}/{len(loader)}"
                f" | 已用时 {elapsed:.1f}s", flush=True,
            )
    if position != len(dataset):
        raise RuntimeError("输出数量与研究区行数不一致。")
    return probabilities


def save_results(region, probabilities, model, metadata, elapsed):
    module_tag = f"{MODULE_NAME}_mod-{'+'.join(model.branches)}"
    output_dir = OUTPUT_ROOT / module_tag
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保留原表所有列、原始行序和经纬度，仅追加预测为矿点的概率。
    # 可通过OID直接关联GIS格网，绘制连续的成矿概率分布。
    result = region.copy()
    result["probability"] = probabilities
    result.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    result.to_excel(output_dir / "predictions.xlsx", index=False, sheet_name=SHEET_NAME)

    summary = {
        "module": MODULE_NAME,
        "model_config": model.config,
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": metadata["epoch"],
        "checkpoint_test_metrics": metadata["test_metrics"],
        "region_file": str(REGION_FILE),
        "sheet_name": SHEET_NAME,
        "rows": len(region),
        "probability_description": "预测为矿点（label=1）的概率，取值范围[0, 1]",
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "probability_mean": float(probabilities.mean()),
        "element_columns": metadata["run_config"].get("element_columns", []),
        "neighbor_offsets": metadata["run_config"]["neighbor_offsets"],
        "max_text_length": metadata["run_config"].get("max_text_length"),
        "device": str(next(model.parameters()).device),
        "batch_size": BATCH_SIZE,
        "use_amp": USE_AMP and next(model.parameters()).device.type == "cuda",
        "cache_bert": CACHE_BERT and model.needs_text,
        "inference_seconds": elapsed,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return output_dir


def main():
    if not REGION_FILE.is_file():
        raise FileNotFoundError(f"研究区数据不存在：{REGION_FILE}")
    if BATCH_SIZE < 1 or TEXT_CACHE_BATCH_SIZE < 1 or PRINT_EVERY_BATCHES < 1:
        raise ValueError("批大小和日志间隔必须大于0。")
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境无法使用CUDA，请检查环境或设置DEVICE='cpu'。")
    print(f"模块：{MODULE_NAME} | 设备：{device}\n模型：{CHECKPOINT_PATH}", flush=True)
    start = time.perf_counter()
    model, metadata = load_model(CHECKPOINT_PATH, MODULE_NAME, device)
    run_config = metadata["run_config"]
    region = pd.read_excel(REGION_FILE, sheet_name=SHEET_NAME)
    dataset = RegionDataset(region, model, run_config)
    print(
        f"研究区格网：{len(dataset)} | 文本数（含空文本）：{len(dataset.texts)}",
        flush=True,
    )
    bank = prepare_text_bank(
        model, dataset.texts,
        run_config["max_text_length"] if model.needs_text else None, device,
    )
    probabilities = predict(model, dataset, bank, device)
    output_dir = save_results(
        region, probabilities, model, metadata, time.perf_counter() - start
    )
    print(f"推理完成，已保存全部{len(region)}行：{output_dir}", flush=True)


if __name__ == "__main__":
    main()
