# Qwen2-VL Processor 图片预处理流程

以 `罗小黑.jpg` 为例，梳理一张图从磁盘到模型输入张量的全过程。

## 0. 原图

- 磁盘真实尺寸：**400 × 744（W × H）**，竖图，RGB，无 EXIF 旋转
- 注意：`process_vision_info` 返回的 PIL 图像**已经是 resize 之后**的尺寸，不是原图

## 1. 整体分两步

图片进入模型前会经过两个独立阶段，不要混淆：

| 阶段 | 位置 | 作用 | factor |
|---|---|---|---|
| ① 动态缩放 | `qwen_vl_utils` 的 `fetch_image` / `smart_resize` | 控制 token 预算，把 H、W 对齐到 28 的倍数 | **28** |
| ② patch 切分 + normalize | transformers 的 `Qwen2VLImageProcessor` | 切成 14×14 patch，标准化，展平成张量 | **14** |

第 ① 步在 `vision_process.py` 里完成；第 ② 步在 `processor(...)` 内部完成。

## 2. 第一步：smart_resize（动态分辨率）

代码位置：`qwen_vl_utils/vision_process.py:56`

把 H、W 各 round 到 **28** 的倍数，并保证总像素在 `[3136, 12845056]` 内（即 token 数 4~16384）。超界时再等比缩放，长宽比超 200 直接报错。

- factor = `patch_size(14) × merge_size(2)` = **28**
- min/max_pixels = `token 数 × 28²`，值来自 `preprocessor_config.json`

以原图 400×744 为例：

```
h_bar = round(744/28)*28 = 756
w_bar = round(400/28)*28 = 392
756 × 392 = 296352  # 在区间内，不再缩放
→ resize 到 (392, 756)
```

注意：区间内走的是**独立取整**（宽 400→392 变小，高 744→756 变大），不是严格等比。

## 3. 第二步：image_processor 切 patch

`processor(text=..., images=..., ...)` 内部，resize 后的 392×756 图片被：

1. 按 `patch_size=14` 切成 patch：
   - H 方向：756 / 14 = **54** 个 patch
   - W 方向：392 / 14 = **28** 个 patch
   - T（时间维，图片）：**1**
2. 每个 patch 展平成 `3 × 14 × 14 = 1176` 的向量
3. normalize（减均值除标准差）

## 4. 最终张量对应关系

实跑 `run_processor_only.py` 的输出：

```
image_grid_thw = [[1, 54, 28]]       # T, H, W（patch 数）
pixel_values.shape = (1512, 1176)    # (n_patches, 3*14*14)
input_ids 中 <|image_pad|> 数量 = 378
```

数字对账：

| 量 | 计算 | 结果 |
|---|---|---|
| patch 总数 | T × H × W = 1 × 54 × 28 | **1512** |
| `pixel_values` 行数 | = patch 总数 | 1512 ✓ |
| `pixel_values` 列数 | 3 × 14 × 14 | 1176 ✓ |
| 合并后 image token 数 | T × (H/2) × (W/2) = 1 × 27 × 14 | **378** |
| `<|image_pad|>` 展开数 | = 合并后 token 数 | 378 ✓ |

## 5. chat template 里的占位符展开

`apply_chat_template` 后文本里图像段是：

```
<|vision_start|><|image_pad|><|vision_end|>
```

此时只有 **1 个** `<|image_pad|>`。
`processor(...)` 根据 `image_grid_thw` 把它**展开成 378 个** `<|image_pad|>`——这是 Qwen2-VL processor 最核心的一步。

特殊 token id（2B 模型）：

```
<|vision_start|> = 151652
<|vision_end|>   = 151653
<|image_pad|>    = 151655
```

## 6. 关键结论

- **图片大小不是固定的**：Qwen2-VL 是动态分辨率，不同图得到不同的 `image_grid_thw`，消耗的 image token 数也不同
- **token 预算 = max_pixels / 28² = 16384**：一张图最多 16384 个视觉 token
- **qwen_vl_utils 和 image_processor 各管一段**：前者按 factor=28 控预算，后者按 patch_size=14 切张量
- **看原图尺寸要用 PIL 直接打开磁盘文件**，不能信 `process_vision_info` 返回值（那是 resize 后的）
