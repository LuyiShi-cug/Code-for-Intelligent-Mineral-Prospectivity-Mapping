# 基于 bert-base-chinese 的增量预训练

import logging
import os
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from datasets import load_dataset

# =========================
# logger配置
# =========================
log_dir = "./logs"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "hubeiv2_train_log.txt")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

# =========================
# 数据集
# =========================
train_path = r"data\geology_train.txt"
valid_path = r"data\geology_valid.txt"

data_files = {"train": train_path, "validation": valid_path}
raw_datasets = load_dataset("text", data_files=data_files)

logging.info("Dataset loaded")
logging.info(f"Train samples: {len(raw_datasets['train'])}")
logging.info(f"Validation samples: {len(raw_datasets['validation'])}")

# =========================
# 模型与分词器
# =========================
model_name = "bert-base-chinese"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForMaskedLM.from_pretrained(model_name)

logging.info(f"Base model: {model_name}")

# =========================
# 数据处理
# =========================
max_seq_length = 512

def tokenize_function(examples):
    texts = [line for line in examples["text"] if line and not line.isspace()]
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_seq_length,
        return_special_tokens_mask=True,
    )

tokenized_datasets = raw_datasets.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

logging.info(f"Max sequence length: {max_seq_length}")

# =========================
# MLM Data Collator
# =========================
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15
)

logging.info("Data collator initialized (MLM, p=0.15)")

# =========================
# 训练参数
# =========================
training_args = TrainingArguments(
    output_dir="./models/mlm/hubei-v2",
    overwrite_output_dir=True,
    do_train=True,
    do_eval=True,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=30,
    save_steps=5000,
    save_total_limit=3,
    logging_dir=log_dir,          # TensorBoard 日志
    logging_steps=50,
    report_to="tensorboard",
)

logging.info("TrainingArguments configured")
logging.info(f"Epochs: {training_args.num_train_epochs}")
logging.info(f"Train batch size per device: {training_args.per_device_train_batch_size}")

# =========================
# Trainer
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# =========================
# 开始训练
# =========================
logging.info("Start training")
trainer.train()
logging.info("Training finished")

# =========================
# 保存模型
# =========================
trainer.save_model("./models/mlm/hubei-v2")
tokenizer.save_pretrained("./models/mlm/hubei-v2")

logging.info("Model and tokenizer saved")
