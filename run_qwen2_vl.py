"""
Qwen2-VL-2B-Instruct 推理示例
使用 transformers + qwen-vl-utils 进行多模态推理
"""

import os
import subprocess

import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from transformers.models.qwen2_vl.processing_qwen2_vl import Qwen2VLProcessor
from qwen_vl_utils import process_vision_info


def query_nvidia_smi() -> dict[int, dict[str, float | str]]:
    """返回 {gpu_index: {'name': ..., 'total_mib': ..., 'used_mib': ..., 'proc_mib': ...}}.
    proc_mib 是当前进程在该卡上的驱动口径显存占用（即 nvidia-smi 里看到的数字）。"""
    pid = os.getpid()
    result = {}

    try:
        # 1) 整卡占用
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            text=True,
        )
        for line in out.strip().splitlines():
            idx_s, name, total, used = [x.strip() for x in line.split(",")]
            result[int(idx_s)] = {
                "name": name,
                "total_mib": float(total),
                "used_mib": float(used),
                "proc_mib": 0.0,
            }

        # 2) 当前进程的占用
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-compute-apps=gpu_uuid,pid,used_memory",
             "--format=csv,noheader,nounits"],
            text=True,
        )
        # 把 uuid 映射回 index
        uuid_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid",
             "--format=csv,noheader"],
            text=True,
        )
        uuid_to_idx = {}
        for line in uuid_out.strip().splitlines():
            idx_s, uuid = [x.strip() for x in line.split(",", 1)]
            uuid_to_idx[uuid] = int(idx_s)

        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 3:
                continue
            uuid, p_pid, used = parts
            if int(p_pid) == pid and uuid in uuid_to_idx:
                result[uuid_to_idx[uuid]]["proc_mib"] = float(used)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"[WARN] nvidia-smi 查询失败: {e}")

    return result


def main() -> None:
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    model_id: str = os.path.join(base_dir, ".models/Qwen2-VL-2B-Instruct")
    device: str = "cuda"
    print(f"[INFO] 使用设备: {device}")
    print(f"[INFO] 加载模型: {model_id}")

    # 加载模型 (使用 bfloat16 节省显存)
    model: Qwen2VLForConditionalGeneration = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # 加载 processor
    processor: Qwen2VLProcessor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    # 使用本地图片
    image_path: str = os.path.join(base_dir, "罗小黑.jpg")
    print(f"[INFO] 使用图片: {image_path}")

    # 构建多模态消息
    messages: list[dict[str, object]] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                },
                {
                    "type": "text",
                    "text": "请描述这张图片中有什么？",
                },
            ],
        }
    ]

    # 处理输入
    text: str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    print(f"[INFO] 输入 shape: {inputs['input_ids'].shape}")
    print(f"[INFO] 开始推理...")

    # 生成
    with torch.no_grad():
        generated_ids: torch.Tensor = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    # 截取生成部分
    generated_ids_trimmed: list[torch.Tensor] = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    # 解码
    output_text: list[str] = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    print("\n" + "=" * 60)
    print("模型输出:")
    print("=" * 60)
    print(output_text[0])
    print("=" * 60)

    # 打印显存占用并保持进程不退出，方便观察
    smi: dict[int, dict[str, float | str]] = query_nvidia_smi()

    print("\n[显存占用]")
    for i in range(torch.cuda.device_count()):
        alloc: float = torch.cuda.memory_allocated(i) / 1024**3
        reserved: float = torch.cuda.memory_reserved(i) / 1024**3
        peak: float = torch.cuda.max_memory_allocated(i) / 1024**3
        info: dict[str, float | str] = smi.get(i, {})
        proc_gib: float = float(info.get("proc_mib", 0.0)) / 1024
        total_gib: float = float(info.get("total_mib", 0.0)) / 1024
        used_gib: float = float(info.get("used_mib", 0.0)) / 1024
        pct: float = (used_gib / total_gib * 100) if total_gib else 0.0

        print(f"  GPU {i} ({torch.cuda.get_device_name(i)}):")
        print(f"    PyTorch 已分配 : {alloc:.2f} GiB")
        print(f"    PyTorch 已预留 : {reserved:.2f} GiB")
        print(f"    PyTorch 峰值   : {peak:.2f} GiB")
        print(f"    本进程 (驱动)  : {proc_gib:.2f} GiB  <-- 跟 nvidia-smi 一致")
        print(f"    整卡已用/总量  : {used_gib:.2f} / {total_gib:.2f} GiB ({pct:.0f}%)")

    print("\n进程保持中，可以另开终端执行 watch -n 0.5 nvidia-smi 查看实际显存占用。")
    print("按 Enter 退出...")
    input()


if __name__ == "__main__":
    main()
