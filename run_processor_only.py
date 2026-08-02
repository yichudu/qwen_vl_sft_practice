"""
只走 processor 流程，不加载模型权重 —— 方便在 Mac 上打断点单步看。

断点建议（VSCode 里在行号左边点一下）：
  1. text = processor.apply_chat_template(...)     # 看模板渲染出来的文本
  2. image_inputs, video_inputs = process_vision_info(messages)  # 看图片是怎么被读进来的
  3. inputs = processor(...)                       # 看图像 token 化 + patch 切分的最终结果
  4. 下面的逐字段打印                                # 看 input_ids / pixel_values / image_grid_thw

运行：
  /opt/miniforge3/bin/python run_processor_only.py
或在 VSCode 里 F5（选 "Python: 当前文件"）。
"""

import os

import torch
from transformers import AutoProcessor, Qwen2VLProcessor
from qwen_vl_utils import process_vision_info


def show(name: str, x) -> None:
    """随手打印一个值的类型 / shape / dtype，方便在断点里直接调用。"""
    if isinstance(x, torch.Tensor):
        print(f"{name}: Tensor shape={tuple(x.shape)} dtype={x.dtype}")
    elif isinstance(x, (list, tuple)):
        print(f"{name}: {type(x).__name__} len={len(x)}")
        if len(x) > 0 and not isinstance(x[0], (int, float, str)):
            print(f"    [0] type={type(x[0]).__name__}")
    elif isinstance(x, str):
        print(f"{name}: str (len={len(x)})")
    else:
        print(f"{name}: {type(x).__name__} = {x!r}")


def main() -> None:
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    model_id: str = os.path.join(base_dir, ".models/Qwen2-VL-2B-Instruct")
    image_path: str = os.path.join(base_dir, "罗小黑.jpg")

    # --- 只加载 processor，不加载模型权重 --------------------------------------
    # 这一步会读 tokenizer + image_processor + chat_template，CPU 即可。
    processor :Qwen2VLProcessor= AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    print(f"[INFO] processor 类型: {type(processor).__name__}")
    print(f"[INFO] image_processor 类型: {type(processor.image_processor).__name__}")
    print(f"[INFO] tokenizer 类型: {type(processor.tokenizer).__name__}")

    # --- 1. 构造多模态 messages ------------------------------------------------
    messages: list[dict[str, object]] = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": "请描述这张图片中有什么？"},
            ],
        }
    ]

    # --- 2. apply_chat_template: messages -> 一段含图像占位符的文本 --------------
    # tokenize=False: 只返回字符串，不做分词。
    # add_generation_prompt=True: 末尾追加 assistant 起始标记，引导模型生成。
    text: str = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    print("\n======= apply_chat_template 输出 =======")
    print(text)
    print(f"（字符串长度 {len(text)}）")
    # Qwen2-VL 的图像占位符是 <|vision_start|><|image_pad|><|vision_end|>
    # 后面 processor() 会把 <|image_pad|> 展开成实际数量的 image token。

    # --- 3. process_vision_info: 读取图片/视频 ---------------------------------
    # qwen_vl_utils 这个工具把 messages 里的 image 字段读成 PIL.Image（视频读成帧序列）。
    image_inputs, video_inputs = process_vision_info(messages)
    print("\n======= process_vision_info 输出 =======")
    show("image_inputs", image_inputs)
    show("video_inputs", video_inputs)
    if image_inputs:
        img0 = image_inputs[0]
        print(f"    image[0].size (W,H) = {img0.size}")
        print(f"    image[0].mode       = {img0.mode}")

    # --- 4. processor.__call__: 文本+图像 -> 模型输入张量 -----------------------
    # 内部干了三件事：
    #   a) 对文本分词，得到 input_ids
    #   b) 对图片做 resize / normalize / patch 切分，得到 pixel_values
    #   c) 按 merge_size 计算每张图实际需要多少个 image token，
    #      并把 input_ids 里的 <|image_pad|> 展开成对应个数
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    print("\n======= processor 输出 (BatchEncoding) =======")
    print(f"keys = {list(inputs.keys())}")
    for k, v in inputs.items():
        show(f"  {k}", v)

    # --- 5. 详细看几个关键张量 ------------------------------------------------
    input_ids: torch.Tensor = inputs["input_ids"]
    print("\n======= input_ids 细节 =======")
    print(f"shape           = {tuple(input_ids.shape)}  # (batch=1, seq_len)")

    # 找到 image token 的范围，确认展开后的长度
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vision_start_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    print(f"<|image_pad|>    token id = {image_token_id}")
    print(f"<|vision_start|> token id = {vision_start_id}")
    print(f"<|vision_end|>   token id = {vision_end_id}")

    n_image_tokens = int((input_ids == image_token_id).sum().item())
    print(f"input_ids 中 <|image_pad|> 数量 = {n_image_tokens}")

    # 解码回文本看一眼（skip_special_tokens=False 才能看到占位符）
    decoded = processor.tokenizer.decode(input_ids[0], skip_special_tokens=False)
    print("\n======= tokenizer.decode 回原文（含 special tokens）=======")
    print(decoded)

    if "pixel_values" in inputs:
        pixel_values: torch.Tensor = inputs["pixel_values"]
        print("\n======= pixel_values 细节 =======")
        print(f"shape    = {tuple(pixel_values.shape)}  # (n_patches, channels*patch^2)")
        print(f"dtype    = {pixel_values.dtype}")
        print(f"min/max  = {pixel_values.min().item():.3f} / {pixel_values.max().item():.3f}")

    if "image_grid_thw" in inputs:
        grid: torch.Tensor = inputs["image_grid_thw"]
        print("\n======= image_grid_thw 细节 =======")
        print(f"shape = {tuple(grid.shape)}  # (n_images, 3) -> T, H, W（patch 数）")
        print(f"value = {grid.tolist()}")
        t, h, w = grid[0].tolist()
        print(f"单张图片 patch 总数 = T*H*W = {t}*{h}*{w} = {t*h*w}")
        print(f"merge_size={processor.image_processor.merge_size}，"
              f"合并后 image token 数 = T*(H/merge)*(W/merge) = "
              f"{t*(h//processor.image_processor.merge_size)*(w//processor.image_processor.merge_size)}")
        # 这个数字应该等于上面的 n_image_tokens，对得上就说明 <|image_pad|> 展开正确。

    # --- 6. 反向验证：把 input_ids 截掉图像段，只看纯文本部分 -------------------
    # 找到 vision_end 之后的 token，看人类可读的提问
    end_pos = int((input_ids[0] == vision_end_id).nonzero().item())
    text_part_ids = input_ids[0, end_pos + 1:]
    text_part = processor.tokenizer.decode(text_part_ids, skip_special_tokens=True)
    print("\n======= vision_end 之后的纯文本 =======")
    print(repr(text_part))

    print("\n[DONE] processor 流程结束（没有加载模型权重）。")


if __name__ == "__main__":
    main()


"""
[INFO] processor 类型: Qwen2VLProcessor
[INFO] image_processor 类型: Qwen2VLImageProcessor
[INFO] tokenizer 类型: Qwen2Tokenizer

======= apply_chat_template 输出 =======
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>请描述这张图片中有什么？<|im_end|>
<|im_start|>assistant

（字符串长度 163）

======= process_vision_info 输出 =======
image_inputs: list len=1
    [0] type=Image
video_inputs: NoneType = None
    image[0].size (W,H) = (392, 756)
    image[0].mode       = RGB

======= processor 输出 (BatchEncoding) =======
keys = ['input_ids', 'attention_mask', 'mm_token_type_ids', 'pixel_values', 'image_grid_thw']
  input_ids: Tensor shape=(1, 406) dtype=torch.int64
  attention_mask: Tensor shape=(1, 406) dtype=torch.int64
  mm_token_type_ids: Tensor shape=(1, 406) dtype=torch.int64
  pixel_values: Tensor shape=(1512, 1176) dtype=torch.float32
  image_grid_thw: Tensor shape=(1, 3) dtype=torch.int64

======= input_ids 细节 =======
shape           = (1, 406)  # (batch=1, seq_len)
<|image_pad|>    token id = 151655
<|vision_start|> token id = 151652
<|vision_end|>   token id = 151653
input_ids 中 <|image_pad|> 数量 = 378

======= tokenizer.decode 回原文（含 special tokens）=======
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>请描述这张图片中有什么？<|im_end|>
<|im_start|>assistant


======= pixel_values 细节 =======
shape    = (1512, 1176)  # (n_patches, channels*patch^2)
dtype    = torch.float32
min/max  = -1.792 / 2.146

======= image_grid_thw 细节 =======
shape = (1, 3)  # (n_images, 3) -> T, H, W（patch 数）
value = [[1, 54, 28]]
单张图片 patch 总数 = T*H*W = 1*54*28 = 1512
merge_size=2，合并后 image token 数 = T*(H/merge)*(W/merge) = 378

======= vision_end 之后的纯文本 =======
'请描述这张图片中有什么？\nassistant\n'

[DONE] processor 流程结束（没有加载模型权重）。
"""