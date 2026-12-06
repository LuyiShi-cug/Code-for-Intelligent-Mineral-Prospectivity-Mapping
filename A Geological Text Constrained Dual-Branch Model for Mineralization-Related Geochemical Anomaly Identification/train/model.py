import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel


# ============================================================
# 基础模块：Transformer编码层
# 多头自注意力 + 前馈网络，采用Pre-LayerNorm和残差连接。
# ============================================================
class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, ffn_ratio, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_ratio, dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_attention=False):
        h = self.norm1(x)
        update, weights = self.attention(
            h,
            h,
            h,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        x = x + self.dropout(update)
        x = x + self.ffn(self.norm2(x))
        return x, weights


# ============================================================
# 基础模块：注意力池化
# 将39个元素token读出为一个格网级特征向量。
# 返回池化权重，供后续辅助解释分析。
# ============================================================
class AttentionPooling(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, tokens):
        weights = self.score(tokens).squeeze(-1).softmax(dim=-1)
        feature = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        return feature, weights


# ============================================================
# 一、文本编码模块
# BERT最后一层token表示 -> 线性投影。
# token表示用于交叉注意力，平均池化表示用于文本相似度。
# 冻结时可以接收预先缓存的BERT输出；投影层仍参与训练。
# ============================================================
class TextEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.freeze_bert = config["freeze_bert"]

        # 本地模型来自MLM增量预训练，这里只加载BERT编码器，
        # 不使用MLM预测头，也不使用BERT的pooler。
        self.bert = BertModel.from_pretrained(
            config["bert_path"],
            add_pooling_layer=False,
            local_files_only=True,
        )
        self.projection = nn.Linear(
            self.bert.config.hidden_size,
            config["dim"],
        )

        if self.freeze_bert:
            for parameter in self.bert.parameters():
                parameter.requires_grad = False
        elif config["bert_train_last_n"] > 0:
            # 大于0时，只微调最后N个Transformer层。
            for parameter in self.bert.parameters():
                parameter.requires_grad = False
            for layer in self.bert.encoder.layer[
                -config["bert_train_last_n"]:
            ]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True

        if (
            not self.freeze_bert
            and config["bert_gradient_checkpointing"]
        ):
            self.bert.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bert:
            # 冻结时同时关闭BERT内部dropout。
            self.bert.eval()
        return self

    def forward(self, bank, indices):
        attention_mask = bank["attention_mask"][indices]
        content_mask = bank["content_mask"][indices].bool()

        if "hidden_state" in bank:
            hidden = bank["hidden_state"][indices]
        elif self.freeze_bert:
            with torch.no_grad():
                hidden = self.bert(
                    input_ids=bank["input_ids"][indices],
                    attention_mask=attention_mask,
                ).last_hidden_state
        else:
            hidden = self.bert(
                input_ids=bank["input_ids"][indices],
                attention_mask=attention_mask,
            ).last_hidden_state

        tokens = self.projection(hidden)

        # 池化和交叉注意力排除padding、[CLS]、[SEP]。
        # 空文本使用有效特殊token作为掩码回退，避免全掩码注意力。
        has_content = content_mask.any(dim=-1)
        safe_mask = torch.where(
            has_content.unsqueeze(-1),
            content_mask,
            attention_mask.bool(),
        )

        tokens = tokens * has_content[:, None, None]
        weights = safe_mask.unsqueeze(-1).to(tokens.dtype)
        sentence = (
            (tokens * weights).sum(dim=1)
            / weights.sum(dim=1).clamp_min(1.0)
        )
        return tokens, safe_mask, sentence


# ============================================================
# 二、地化编码模块：FT-Transformer
# 每个元素拥有独立的数值映射权重和偏置：
# token_e = value_e * weight_e + bias_e。
# bias_e及独立映射保留元素身份，不使用普通序列位置编码。
# 保留全部39个元素token，不使用CLS分类输出。
# ============================================================
class GeochemistryEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config["dim"]
        elements = config["num_elements"]

        self.weight = nn.Parameter(torch.empty(elements, dim))
        self.bias = nn.Parameter(torch.empty(elements, dim))
        nn.init.normal_(self.weight, std=0.02)
        nn.init.normal_(self.bias, std=0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim,
                config["num_heads"],
                config["ffn_ratio"],
                config["dropout"],
            )
            for _ in range(config["ft_layers"])
        ])
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, values):
        # values: [N, 39]；tokens: [N, 39, D]
        tokens = values.unsqueeze(-1) * self.weight + self.bias
        for block in self.blocks:
            tokens, _ = block(tokens)
        return self.output_norm(tokens)


# ============================================================
# 三、特征提取模块：谱域
# 中心FT元素表示 -> 交叉注意力 -> 元素级残差门控
# -> 元素自注意力 -> 注意力池化。
# 关闭use_text时，用于无文本的谱域消融实验。
# ============================================================
class SpectralBranch(nn.Module):
    def __init__(self, config, use_text):
        super().__init__()
        self.use_text = use_text
        dim = config["dim"]
        dropout = config["dropout"]

        if use_text:
            self.query_norm = nn.LayerNorm(dim)
            self.cross_attention = nn.MultiheadAttention(
                dim,
                config["num_heads"],
                dropout=dropout,
                batch_first=True,
            )
            self.text_gate = nn.Sequential(
                nn.Linear(dim * 2, config["gate_hidden_dim"]),
                nn.GELU(),
                nn.Linear(config["gate_hidden_dim"], dim),
                nn.Sigmoid(),
            )
            self.condition_norm = nn.LayerNorm(dim)
            self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim,
                config["num_heads"],
                config["ffn_ratio"],
                dropout,
            )
            for _ in range(config["spectral_layers"])
        ])
        self.output_norm = nn.LayerNorm(dim)
        self.pool = AttentionPooling(dim, config["pool_hidden_dim"])

    def forward(
        self,
        center,
        text_tokens=None,
        text_mask=None,
        text_present=None,
        return_attention=False,
    ):
        h = center
        details = {}

        if self.use_text:
            update, cross_weights = self.cross_attention(
                query=self.query_norm(center),
                key=text_tokens,
                value=text_tokens,
                key_padding_mask=~text_mask,
                need_weights=return_attention,
                average_attn_weights=True,
            )
            gate = self.text_gate(torch.cat([center, update], dim=-1))
            update = gate * update * text_present[:, None, None]
            h = self.condition_norm(center + self.dropout(update))

            if return_attention:
                details["spectral_cross_attention"] = cross_weights
                details["spectral_text_gate"] = gate

        for block in self.blocks:
            h, weights = block(h, return_attention)

        feature, pool_weights = self.pool(self.output_norm(h))
        details["spectral_pool_weights"] = pool_weights
        if return_attention and self.blocks:
            details["spectral_self_attention"] = weights

        return feature, details


# ============================================================
# 三、特征提取模块：空间域
# 对每个元素执行多头注意力：
# Query为中心，Key/Value为中心及8邻域。
# 位置嵌入加入Query/Key；Value保持地化表示。
# 文本余弦相似度仅作为logit偏置，系数alpha为共享标量。
# ============================================================
class SpatialBranch(nn.Module):
    def __init__(self, config, use_text):
        super().__init__()
        self.use_text = use_text
        self.dim = config["dim"]
        self.heads = config["num_heads"]
        self.head_dim = self.dim // self.heads

        self.norm1 = nn.LayerNorm(self.dim)
        self.norm2 = nn.LayerNorm(self.dim)
        self.output_norm = nn.LayerNorm(self.dim)

        self.query = nn.Linear(self.dim, self.dim)
        self.key = nn.Linear(self.dim, self.dim)
        self.value = nn.Linear(self.dim, self.dim)
        self.output = nn.Linear(self.dim, self.dim)

        if config["use_position_embedding"]:
            self.position = nn.Parameter(torch.empty(1, 9, 1, self.dim))
            nn.init.normal_(self.position, std=0.02)
        else:
            self.register_parameter("position", None)

        if use_text:
            self.alpha = nn.Parameter(
                torch.tensor(float(config["text_bias_init"]))
            )
        else:
            self.register_parameter("alpha", None)

        self.attention_dropout = nn.Dropout(config["dropout"])
        self.dropout = nn.Dropout(config["dropout"])
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.dim * config["ffn_ratio"]),
            nn.GELU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(self.dim * config["ffn_ratio"], self.dim),
            nn.Dropout(config["dropout"]),
        )
        self.pool = AttentionPooling(
            self.dim, config["pool_hidden_dim"]
        )

    def forward(
        self,
        elements,
        neighbor_mask,
        sentences=None,
        text_present=None,
        return_attention=False,
    ):
        # elements: [B, 9, 39, D]
        batch_size, slots, count, _ = elements.shape
        h = self.norm1(elements)
        positioned = h if self.position is None else h + self.position

        q = self.query(positioned[:, 4]).reshape(
            batch_size, count, self.heads, self.head_dim
        )
        k = self.key(positioned).reshape(
            batch_size, slots, count, self.heads, self.head_dim
        ).permute(0, 2, 3, 1, 4)
        v = self.value(h).reshape(
            batch_size, slots, count, self.heads, self.head_dim
        ).permute(0, 2, 3, 1, 4)

        # scores: [B, 39, heads, 9]
        scores = (
            (q.unsqueeze(-2) * k).sum(dim=-1)
            / math.sqrt(self.head_dim)
        )

        if self.use_text:
            normalized = F.normalize(sentences, dim=-1, eps=1e-8)
            similarity = (
                normalized[:, 4:5] * normalized
            ).sum(dim=-1)
            pair_present = text_present[:, 4:5] & text_present
            similarity = similarity * pair_present
            scores = scores + self.alpha * similarity[:, None, None, :]

        # 中心槽位始终有效，NoData邻域在softmax之前屏蔽。
        scores = scores.masked_fill(
            ~neighbor_mask[:, None, None, :], float("-inf")
        )
        weights = scores.float().softmax(dim=-1).to(v.dtype)

        aggregate = (
            self.attention_dropout(weights).unsqueeze(-1) * v
        ).sum(dim=-2).reshape(batch_size, count, self.dim)

        h = elements[:, 4] + self.dropout(self.output(aggregate))
        h = h + self.ffn(self.norm2(h))
        feature, pool_weights = self.pool(self.output_norm(h))

        details = {"spatial_pool_weights": pool_weights}
        if return_attention:
            details["spatial_attention"] = weights.mean(dim=2)

        return feature, details


# ============================================================
# 四、特征融合模块
# 每个分支分别LayerNorm -> 独立sigmoid门控 -> 拼接。
# 门控之后不再单独归一化，避免标量门控被抵消。
# 纯地化、纯文本等消融也使用同一融合接口。
# ============================================================
class FeatureFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.names = tuple(config["branches"])
        self.use_gate = config["use_fusion_gate"]
        dim = config["dim"]

        self.norms = nn.ModuleDict({
            name: nn.LayerNorm(dim) for name in self.names
        })

        if self.use_gate:
            gate_output = 1 if config["fusion_gate_type"] == "scalar" else dim
            self.gates = nn.ModuleDict({
                name: nn.Sequential(
                    nn.Linear(dim, config["gate_hidden_dim"]),
                    nn.GELU(),
                    nn.Linear(config["gate_hidden_dim"], gate_output),
                    nn.Sigmoid(),
                )
                for name in self.names
            })

    def forward(self, features):
        outputs, details = [], {}

        for name in self.names:
            z = features[name]
            normalized = self.norms[name](z)
            gate = (
                self.gates[name](normalized)
                if self.use_gate
                else normalized.new_ones(normalized.shape[0], 1)
            )

            outputs.append(gate * normalized)
            details[f"{name}_features"] = z
            details[f"{name}_normalized_features"] = normalized
            details[f"{name}_gate"] = gate

        fused = torch.cat(outputs, dim=-1)
        details["fused_features"] = fused
        return fused, details


# ============================================================
# 五、完整模型与预测模块
# 谱域、空间域、中心地化、中心文本可按配置独立启用。
# 预测方法：两层MLP，训练输出logit，评估时再使用sigmoid。
# ============================================================
class MineralPredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.branches = tuple(config["branches"])

        self.spectral_text = (
            "spectral" in self.branches and config["spectral_use_text"]
        )
        self.spatial_text = (
            "spatial" in self.branches and config["spatial_use_text"]
        )
        self.needs_text = (
            self.spectral_text
            or self.spatial_text
            or "text" in self.branches
        )
        self.needs_geo = any(
            name in self.branches for name in ("spectral", "spatial", "geo")
        )

        if self.needs_text:
            self.text_encoder = TextEncoder(config)
        if self.needs_geo:
            self.geo_encoder = GeochemistryEncoder(config)
        if "spectral" in self.branches:
            self.spectral = SpectralBranch(config, self.spectral_text)
        if "spatial" in self.branches:
            self.spatial = SpatialBranch(config, self.spatial_text)
        if "geo" in self.branches:
            self.geo_pool = AttentionPooling(
                config["dim"], config["pool_hidden_dim"]
            )

        self.fusion = FeatureFusion(config)
        self.classifier = nn.Sequential(
            nn.Linear(
                len(self.branches) * config["dim"],
                config["classifier_hidden_dim"],
            ),
            nn.GELU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["classifier_hidden_dim"], 1),
        )

    def forward(
        self,
        batch,
        text_bank=None,
        return_details=False,
        return_attention=False,
    ):
        features, details = {}, {}
        center = all_elements = None

        if self.needs_geo:
            geo = batch["geo"]
            if "spatial" in self.branches:
                b, s, e = geo.shape
                all_elements = self.geo_encoder(
                    geo.reshape(b * s, e)
                ).reshape(b, s, e, self.config["dim"])
                center = all_elements[:, 4]
            else:
                center = self.geo_encoder(geo[:, 4])

        center_tokens = center_mask = center_sentence = sentences = None
        center_present = all_present = None

        if self.needs_text:
            # 有空间文本偏置时编码9槽位，否则只编码中心文本。
            codes = (
                batch["text_index"]
                if self.spatial_text
                else batch["text_index"][:, 4:5]
            )
            b, s = codes.shape
            unique, inverse = torch.unique(
                codes.reshape(-1), return_inverse=True
            )

            tokens, masks, pooled = self.text_encoder(text_bank, unique)
            length, dim = tokens.shape[1:]
            tokens = tokens[inverse].reshape(b, s, length, dim)
            masks = masks[inverse].reshape(b, s, length)
            sentences = pooled[inverse].reshape(b, s, dim)

            center_slot = 4 if s == 9 else 0
            center_tokens = tokens[:, center_slot]
            center_mask = masks[:, center_slot]
            center_sentence = sentences[:, center_slot]
            all_present = codes.ne(0)
            center_present = all_present[:, center_slot]

        if "spectral" in self.branches:
            z, auxiliary = self.spectral(
                center,
                center_tokens,
                center_mask,
                center_present,
                return_attention,
            )
            features["spectral"] = z
            details.update(auxiliary)

        if "spatial" in self.branches:
            z, auxiliary = self.spatial(
                all_elements,
                batch["neighbor_mask"],
                sentences,
                all_present,
                return_attention,
            )
            features["spatial"] = z
            details.update(auxiliary)

        if "geo" in self.branches:
            features["geo"], weights = self.geo_pool(center)
            details["geo_pool_weights"] = weights

        if "text" in self.branches:
            features["text"] = center_sentence

        fused, fusion_details = self.fusion(features)
        output = {"logits": self.classifier(fused).squeeze(-1)}

        if return_details:
            details.update(fusion_details)
            output["details"] = details

        return output