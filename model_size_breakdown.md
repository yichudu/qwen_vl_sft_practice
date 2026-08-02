# Qwen2-VL-2B 模型大小拆解

基于 [.models/Qwen2-VL-2B-Instruct/config.json](.models/Qwen2-VL-2B-Instruct/config.json) 计算，总参数量约 **2.17B**。

模型 = 语言模型（~1.54B，约 71%）+ 视觉编码器（~0.63B，约 29%）。

---

## 一、关键配置项

### 语言模型

| 配置项 | 值 | 作用 |
|---|---:|---|
| `num_hidden_layers` | 28 | Transformer 层数 |
| `hidden_size` (H) | 1536 | 隐藏维度，模型宽度 |
| `intermediate_size` (I) | 8960 | MLP 中间维度（≈5.83×H）|
| `num_attention_heads` (QH) | 12 | Query 头数（head_dim = 128）|
| `num_key_value_heads` (KVH) | 2 | KV 头数（GQA，远小于 QH）|
| `vocab_size` (V) | 151936 | 词表大小 |
| `tie_word_embeddings` | true | embedding 与 lm_head 共享权重 |

### 视觉编码器（`vision_config`）

| 配置项 | 值 | 作用 |
|---|---:|---|
| `depth` | 32 | ViT 层数（比 LLM 还多）|
| `embed_dim` (Eh) | 1280 | ViT 隐藏维度 |
| `num_heads` | 16 | 注意力头数（标准 MHA，不用 GQA）|
| `mlp_ratio` | 4 | MLP 中间维度倍数 |
| `patch_size` | 14 | 空间 patch 大小 |
| `temporal_patch_size` | 2 | 时间 patch 大小 |
| `spatial_merge_size` | 2 | 2×2 视觉 token 合并为 1 |
| `in_chans` | 3 | RGB 三通道 |

### 不影响参数数量的项
- `torch_dtype: bfloat16` — 只影响显存字节数，不影响参数个数
- `max_position_embeddings` / `sliding_window` — 影响序列长度与计算量
- `rope_scaling` / `rope_theta` / `hidden_act` / `rms_norm_eps` — 无参数

---

## 二、语言模型参数计算

```
head_dim = H / QH = 1536 / 12 = 128
```

### Embedding（与 lm_head 共享，只算一份）

```
embed = V × H = 151936 × 1536 = 233.4 M
```

> 若 `tie_word_embeddings=false`，这里会翻倍，直接多 233M。

### 每层 Transformer

**Attention（GQA）：**
```
Q = H × QH × head_dim = 1536 × 12 × 128 = 2.36 M   (= H×H)
K = H × KVH × head_dim = 1536 × 2 × 128 = 0.39 M
V = H × KVH × head_dim = 1536 × 2 × 128 = 0.39 M
O = QH × head_dim × H  = 12 × 128 × 1536 = 2.36 M  (= H×H)
attn 合计 = 5.51 M
```

**MLP（SwiGLU，gate / up / down 三个矩阵）：**
```
gate = H × I = 1536 × 8960 = 13.76 M
up   = H × I = 1536 × 8960 = 13.76 M
down = I × H = 8960 × 1536 = 13.76 M
mlp 合计 = 41.29 M
```

**RMSNorm（每层 2 个）：**
```
norms = 2 × H = 3 K  ← 可忽略
```

**每层合计：**
```
per_layer = 5.51 + 41.29 + 0.003 ≈ 46.80 M
```

### 语言模型总计

```
LLM = embed + L × per_layer + final_norm
    = 233.4M + 28 × 46.80M + 1.5K
    ≈ 1.544 B
```

其中 MLP 占每层的 **88%**，是最大头；attention 因 GQA 被压到 12%。

---

## 三、视觉编码器参数计算

### Patch Embedding
```
patch_embed = (patch × patch × temporal × in_chans) × embed_dim
            = (14 × 14 × 2 × 3) × 1280
            = 1176 × 1280
            = 1.51 M
```

### 每层 ViT（标准 MHA，无 GQA）
```
QKV = embed_dim × embed_dim × 3 = 1280³ × 3 = 4.92 M
O   = embed_dim × embed_dim     = 1.64 M
attn 合计 = 6.55 M

MLP = embed_dim × (embed_dim×mlp_ratio) × 2
    = 1280 × 5120 × 2 = 13.11 M

norms = 2 × embed_dim = 2.6 K

per_layer = 6.55 + 13.11 + 0.003 ≈ 19.66 M
```

### 视觉编码器总计
```
ViT = patch_embed + depth × per_layer
    = 1.51M + 32 × 19.66M
    ≈ 0.631 B
```

> 注：实际还有一个 merger（2×2 spatial merge 后接 2 层 MLP 把 Eh=1280 映射到 H=1536），参数约几十 M 量级，这里为简化忽略。

---

## 四、汇总

| 模块 | 参数量 | 占比 |
|---|---:|---:|
| Embedding（共享）| 233 M | 11% |
| LLM layers × 28 | 1310 M | 60% |
| ViT patch_embed | 1.5 M | <1% |
| ViT layers × 32 | 629 M | 29% |
| **合计** | **≈ 2.17 B** | 100% |

显存占用（bf16 权重，2 bytes/参数）：
```
2.17B × 2 B ≈ 4.34 GiB  （仅权重）
```
实际推理还要加 KV cache、激活、CUDA context，通常需要 6–8 GiB。

---

## 五、通用估算公式

对类似 Qwen2 结构的 decoder-only 模型：

```
每层 ≈ 12·H² (attn, GQA下更小) + 3·H·I (SwiGLU MLP)

LLM 总量 ≈ V·H + L × (12·H² + 3·H·I)
```

对 ViT 视觉塔：

```
ViT 总量 ≈ patch_embed + depth × (12·Eh² · 3/4  +  2·Eh²·mlp_ratio)
         ≈ patch_embed + depth × Eh² × (4 + 2·mlp_ratio)   // MHA 近似
```

### 两个最显著的"省参数"开关
1. **GQA**：`num_key_value_heads ≪ num_attention_heads`，把 K/V 投影缩小 QH/KVH 倍。
2. **tie_word_embeddings**：让 embedding 与 lm_head 共享，省 `V × H` 个参数（这里是 233M）。
