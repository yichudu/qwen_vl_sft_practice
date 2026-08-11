"""
最小 demo: 用 tensor.reshape 把"图片"切成 patch
==================================================
用 8x8 方阵模拟图片 (内容 = 1~64), patch_size = 2。
两种写法都得到 shape = [4, 4, 4] 的 patches, 其中 patches[i][j]
表示第 i 块行、第 j 块列的 patch —— 但只有正确写法里它才是 2x2 方块:

    错误: img.reshape(H//p, W//p, -1)           -> [i][j] 是 1x4 横条
    正确: img.reshape(H//p, p, W//p, p)         -> 每个空间维度拆成 (块数, 块内)
             .permute(0, 2, 1, 3)               -> 块号维度挪到外层
             .reshape(H//p, W//p, -1)           -> [i][j] 是 2x2 方块

reshape 不搬数据, 只按行优先重新解读坐标, 所以必须保证
"外层=块号, 内层=块内偏移" 配对, 切出来的才是真块。

运行: python reshape_patch_demo.py   (依赖 torch)
"""

import sys

import torch

# Windows 控制台输出中文防乱码
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

H, W = 8, 8        # 模拟图片: 8x8 方阵
patch_size = 2     # patch 边长


def main():
    img = torch.arange(1, H * W + 1).reshape(H, W)
    n_h, n_w = H // patch_size, W // patch_size   # 块数: 4 x 4
    print(f"模拟图片 (H={H}, W={W}, 内容 = 1~{H * W}):")
    print(img)

    # ── 错误写法: 只拆块数不拆块内, 形状对了内容错了 ──
    wrong = img.reshape(n_h, n_w, -1)             # (4, 4, 4)
    print(f"\n[错误] img.reshape({n_h}, {n_w}, -1) -> {tuple(wrong.shape)}")
    print(f"  wrong[0][0] = {wrong[0][0].tolist()}  <- 第 0 行连续的 4 个像素,")
    print(f"  wrong[0][1] = {wrong[0][1].tolist()}     一条 1x4 横条, 不是 2x2 方块!")

    # ── 正确写法: 每个空间维度拆成 (块数, 块内), 块号挪外层后展平 ──
    patches = (img
               .reshape(n_h, patch_size, n_w, patch_size)  # (块行号, 块内行, 块列号, 块内列)
               .permute(0, 2, 1, 3)                        # (块行号, 块列号, 块内行, 块内列)
               .reshape(n_h, n_w, -1))                     # (4, 4, 4): [i][j] = 一个 patch
    print(f"\n[正确] reshape({n_h},{patch_size},{n_w},{patch_size})"
          f".permute(0,2,1,3).reshape({n_h},{n_w},-1) -> {tuple(patches.shape)}")
    print(f"  patches[0][0] = {patches[0][0].tolist()}  <- 左上角 2x2 方块!")

    # ── 验证: patches[i][j] 应等于原图对应的 2x2 切片 ──
    print(f"\n验证: patches[i][j] vs 原图切片")
    for i in range(n_h):
        for j in range(n_w):
            expect = img[i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size]
            ok = torch.equal(patches[i][j].reshape(patch_size, patch_size), expect)
            print(f"  patches[{i}][{j}] = {str(patches[i][j].tolist()):<22}"
                  f"[{'OK' if ok else '!!'}]")

    print("\n总结: 切 patch = 每个空间维度拆成 (块数, 块内), permute 把块号")
    print("挪到外层再展平; reshape(H//p, W//p, -1) 只会把整行横向切开。")


if __name__ == "__main__":
    main()

"""
拟图片 (H=8, W=8, 内容 = 1~64):
tensor([[ 1,  2,  3,  4,  5,  6,  7,  8],
        [ 9, 10, 11, 12, 13, 14, 15, 16],
        [17, 18, 19, 20, 21, 22, 23, 24],
        [25, 26, 27, 28, 29, 30, 31, 32],
        [33, 34, 35, 36, 37, 38, 39, 40],
        [41, 42, 43, 44, 45, 46, 47, 48],
        [49, 50, 51, 52, 53, 54, 55, 56],
        [57, 58, 59, 60, 61, 62, 63, 64]])

[错误] img.reshape(4, 4, -1) -> (4, 4, 4)
  wrong[0][0] = [1, 2, 3, 4]  <- 第 0 行连续的 4 个像素,
  wrong[0][1] = [5, 6, 7, 8]     一条 1x4 横条, 不是 2x2 方块!

[正确] reshape(4,2,4,2).permute(0,2,1,3).reshape(4,4,-1) -> (4, 4, 4)
  patches[0][0] = [1, 2, 9, 10]  <- 左上角 2x2 方块!

验证: patches[i][j] vs 原图切片
  patches[0][0] = [1, 2, 9, 10]         [OK]
  patches[0][1] = [3, 4, 11, 12]        [OK]
  patches[0][2] = [5, 6, 13, 14]        [OK]
  patches[0][3] = [7, 8, 15, 16]        [OK]
  patches[1][0] = [17, 18, 25, 26]      [OK]
  patches[1][1] = [19, 20, 27, 28]      [OK]
  patches[1][2] = [21, 22, 29, 30]      [OK]
  patches[1][3] = [23, 24, 31, 32]      [OK]
  patches[2][0] = [33, 34, 41, 42]      [OK]
  patches[2][1] = [35, 36, 43, 44]      [OK]
  patches[2][2] = [37, 38, 45, 46]      [OK]
  patches[2][3] = [39, 40, 47, 48]      [OK]
  patches[3][0] = [49, 50, 57, 58]      [OK]
  patches[3][1] = [51, 52, 59, 60]      [OK]
  patches[3][2] = [53, 54, 61, 62]      [OK]
  patches[3][3] = [55, 56, 63, 64]      [OK]

总结: 切 patch = 每个空间维度拆成 (块数, 块内), permute 把块号
挪到外层再展平; reshape(H//p, W//p, -1) 只会把整行横向切开。
"""