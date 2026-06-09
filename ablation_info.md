**已完成消融**

| 消融项 | 设置 | 结果现象 | 结论 |
|---|---|---|---|
| Baseline CURE | `stages=6`, `d_dim=16`, `feat_dim=32`, `h_dim=64`, `lambda_step=0.01` | `val_psnr≈31.x`, `test_psnr≈33.16` | 当前最稳的 CURE 设置 |
| 增加 stage 数 | `stages=8`，其他不变 | `test_psnr≈31.19`，明显下降 | 单纯增加 unfolding 时间步没有收益，可能加重误差累积或优化难度 |
| 增大容量 | `d_dim=24`, `feat_dim=48`, `h_dim=96` | `test_psnr≈32.96`，低于 baseline | 当前瓶颈不是模型容量 |
| 去掉 step loss | `lambda_step=0.0` | `test_psnr≈33.10`，略低于 baseline | `lambda_step=0.01` 有轻微正则收益，但不是主要瓶颈 |
| 中间 stage supervision | `lambda_step=0`, `lambda_stage_rec=0.2` | `test_psnr≈32.59`，下降 | 中间监督过强会破坏逐步展开轨迹 |
| loss 权重扫参 | 扫 `lambda_step` 和较小 `lambda_stage_rec` | 基本都在 `val_psnr≈31.x`, `test_psnr≈33.x` | loss 权重不是主要突破口 |
| SSM 空间交互 | 在对角 SSM 后加 depthwise/pointwise 空间 mixer | 掉 1-2 dB | 简单局部空间 mixer 不适合当前结构，可能扰乱 SSM 动态 |
| 显式物理步 | `x_next = x - eta*g + dx` | 无明显收益 | 直接把当前 `g` 当梯度步使用还不够有效，说明 field 本身可能不是好的下降方向 |

**阶段性判断**

目前 CURE 的性能平台大概在 `val_psnr≈31.x / test_psnr≈33.x`。  
已排除的主要方向：

1. 不是简单容量不足。
2. 不是 stage 数不足。
3. 不是普通 loss 权重没扫好。
4. 简单空间交互不能解决问题。
5. 当前隐式物理场 `g` 直接作为显式梯度步也没有带来收益。

但是值得注意的是，之前有两次比较大的提升，一是将1x1卷积改为3x3卷积，二是引入了隐式物理场 `g`取代显式梯度步y-x。这说明 CURE 的核心改进点可能在于更有效的特征交互和更合理的 unfolding 轨迹，而不是单纯增加容量或监督。