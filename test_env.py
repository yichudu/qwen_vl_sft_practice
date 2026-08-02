"""
环境检测脚本
检查 PyTorch、CUDA、GPU、以及相关依赖是否可用
"""

import sys
import importlib


def check_module(name, display_name=None):
    """检查模块是否已安装，返回版本号或 None"""
    display_name = display_name or name
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "未知")
        print(f"  [OK] {display_name}: {version}")
        return mod
    except ImportError:
        print(f"  [缺失] {display_name} 未安装")
        return None


def main():
    print("=" * 60)
    print("环境检测")
    print("=" * 60)

    # Python 版本
    print(f"\nPython: {sys.version}")

    # 基础依赖
    print("\n依赖库:")
    torch = check_module("torch", "PyTorch")
    check_module("transformers")
    check_module("PIL", "Pillow")
    check_module("numpy")
    check_module("qwen_vl_utils", "qwen-vl-utils")
    check_module("accelerate")

    # CUDA / GPU 信息
    print("\nCUDA / GPU:")
    if torch is None:
        print("  [跳过] PyTorch 未安装，无法检测 CUDA")
        return

    cuda_available = torch.cuda.is_available()
    print(f"  torch.cuda.is_available(): {cuda_available}")

    if cuda_available:
        print(f"  CUDA 版本: {torch.version.cuda}")
        print(f"  cuDNN 版本: {torch.backends.cudnn.version()}")
        device_count = torch.cuda.device_count()
        print(f"  GPU 数量: {device_count}")
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}")
            print(f"         显存: {props.total_memory / 1024**3:.2f} GB")
            print(f"         算力: {props.major}.{props.minor}")

        # 简单的张量计算测试
        print("\n张量计算测试 (CUDA):")
        try:
            x = torch.randn(1000, 1000, device="cuda")
            y = torch.randn(1000, 1000, device="cuda")
            z = x @ y
            torch.cuda.synchronize()
            print(f"  [OK] 矩阵乘法成功, 结果 shape: {z.shape}, dtype: {z.dtype}")
        except Exception as e:
            print(f"  [失败] CUDA 张量计算出错: {e}")
    else:
        print("  [提示] CUDA 不可用，模型将以 CPU 运行（会比较慢）")
        # 确认 torch 的构建信息
        print(f"  PyTorch 构建版本: {torch.__version__}")
        if "+cpu" in torch.__version__:
            print("  -> 当前安装的是 CPU 版本，如需 GPU 支持请安装对应 CUDA 版本的 PyTorch")

    print("\n" + "=" * 60)
    print("检测完成")
    print("=" * 60)


if __name__ == "__main__":
    main()


"""
Python: 3.12.13 (main, Jun 11 2026, 17:07:43) [GCC 11.4.0]

依赖库:
  [OK] PyTorch: 2.10.0+cu128
  [OK] transformers: 5.8.1
  [OK] Pillow: 11.3.0
  [OK] numpy: 2.5.0
  [OK] qwen-vl-utils: 未知
  [OK] accelerate: 1.14.0

CUDA / GPU:
  torch.cuda.is_available(): True
  CUDA 版本: 12.8
  cuDNN 版本: 91002
  GPU 数量: 1
  GPU 0: NVIDIA A10
         显存: 22.18 GB
         算力: 8.6
"""