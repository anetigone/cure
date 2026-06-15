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
| SAM-lite stage feedback | 新增 `cure_sam_lite`：每个 stage 从 SSM `update_features` 生成 `x_next` 和 feedback feature，下一 stage 将 feedback 编码后拼入 `u` | `val_psnr≈32.62`, `test_psnr≈34.19` | 跨 stage 图像反馈/特征反馈是有效突破口，单独带来约 `+1.0 dB test` |
| SAM-lite + 小权重中间监督 | 在 SAM-lite 上设 `lambda_stage_rec=0.02` | `val_psnr≈32.53`, `test_psnr≈34.04`，较 SAM-lite 下降 | 即使小权重中间图像监督也会伤害轨迹；后续默认保持 `lambda_stage_rec=0` |
| SAM-lite + 1-level Tiny U-Net prior | `cure_sam_unet`, `unet_prior_depth=1`, `unet_prior_init_scale=0.1` | `val_psnr≈32.80`, `test_psnr≈34.60` | 在 SAM-lite 前加入多尺度 prior 有效，说明当前主要缺口仍是图像先验/上下文 |
| 1-level Tiny U-Net prior scale 扫参 | `init_scale=0.05 / 0.1 / 0.2` | `0.05`: `val≈32.70`, `test≈34.13`; `0.1`: `val≈32.80`, `test≈34.60`; `0.2`: `val≈32.84`, `test≈34.65` | prior 稍强更好，但 1-level 已接近饱和；继续单纯增大 scale 收益很小 |
| 2-level Tiny U-Net prior，未限幅 | `unet_prior_depth=2`, `init_scale=0.2` | 前期正常，约 40+ epoch 后 loss 变成 NaN | 更深 prior + feedback 回路存在中后期放大风险，需要对 residual/scale 做稳定约束 |
| 2-level Tiny U-Net prior，限幅稳定版 | `unet_prior_depth=2`, `init_scale=0.1`, `max_scale=0.2`, `delta_bound=1.0`；`res_scale=tanh(raw)*max_scale`, `delta=tanh(out)*delta_bound` | `val_psnr≈33.02`, `test_psnr≈34.68` | 当前最优 CURE variant；2-level prior 稳定后略优于 1-level，但 test 提升较小 |
| Learnable GDM pre-step | 在每个 unfolding step 前加入 DGUNet 风格 `x_dc = x - r * phit(phi(x)-y)`，后续 implicit field、feature encoding 和 SAM image update 均基于 `x_dc` | `val_psnr≈32.8`, `test_psnr≈34.5`，较 2-level 稳定版略降 | 直接引入 DGUNet image-domain GDM 会干扰当前 SAM+prior 已学到的轨迹；该方向暂不继续 |
| 2-level Tiny U-Net prior + HIN/CA block | `unet_prior_depth=2`, `init_scale=0.1`, `max_scale=0.2`, `delta_bound=1.0`, `unet_prior_block_type=hinca`；将 prior 内部 `ConvBlock` 替换为 HIN + Channel Attention residual block | `val_psnr≈34.8`, `test_psnr≈36.6` | 当前最优 CURE variant；说明主要缺口在 prior block 的表达力/归一化/通道重标定，而不是显式 GDM 轨迹 |

**Rain100H 当前协议补充实验**

说明：以下结果基于当前仓库的 Rain100H 随机 split 协议（`split=[0.75,0.15,0.10]`），不直接对应 DGUNet 论文的官方混合训练集 + 独立 Rain100H test 协议。

| 实验项 | 设置 | 结果现象 | 结论 |
|---|---|---|---|
| DGUNet baseline | 当前仓库 DGUNet，同一 Rain100H split | `val_psnr=25.19`, `test_psnr=27.17`, `test_ssim=0.812` | 当前协议下 DGUNet 仍是 PSNR baseline |
| CURE baseline | 旧版 Rain100H CURE 设置：2-level HIN/CA prior，feature projection 仍为 `ConvBlock` | `val_psnr=24.84`, `test_psnr=26.42` | 较 DGUNet 低 `0.35/0.75 dB`，需要追回 test 差距 |
| 随机 flip/rotate augmentation | 在随机 crop 后加入 flip/rotate | 较 baseline 约掉 `0.4 dB` | 当前 split 下不是缺正则，增强反而伤性能 |
| augmentation + edge loss | augmentation 基础上加入 edge reconstruction loss | 较 baseline 约掉 `0.6 dB` | loss/augmentation 方向暂不继续 |
| Gated SAM image update | `x_next=x+sigmoid(gate)*tanh(delta)`，保守 gate 初始化 | `val_psnr=24.70`, `test_psnr=26.44` | test 基本不变，门控图像更新不是主要瓶颈；代码已回退 |
| High-pass degradation encoder | 让初始 `d_enc` 输入 `[y, y-blur(y)]` | `val_psnr=24.87`, `test_psnr=26.74` | 有小幅收益，但幅度有限；不作为当前保留结构 |
| Feature projection HIN/CA block | 将 `UnfoldingStep` 中 `fx/fy/fg/fsam` 从 `ConvBlock` 替换为可配置 block，并在新配置中设为 `HINCAConvBlock` | `val_psnr=25.16`, `test_psnr=26.76`, `test_ssim=0.816` | PSNR 仍略低于 DGUNet，但缩小差距；SSIM 已高于 DGUNet，说明特征投影的 HIN/CA 对结构恢复有效，当前保留 |
| Feature HIN/CA + prior Degradation SFT | `derain_cure_rain100h.json`；在 Tiny U-Net prior 的 encoder/bottleneck/decoder feature 上加入由 `d` 生成的 SFT 调制，最后一层零初始化 | `val_psnr=25.52`, `test_psnr=27.14`, `test_ssim=0.8218` | 基本追平 DGUNet 的 test PSNR（仅低 `0.03 dB`），SSIM 明显高于 DGUNet；说明 Rain100H 的剩余缺口主要来自退化条件化 prior，而不是更强显式 GDM 或数据增强 |

**阶段性判断**

早期单尺度 CURE 的性能平台大概在 `val_psnr≈31.x / test_psnr≈33.x`，加入 SAM-lite 和 Tiny U-Net prior 后提升到 `val_psnr≈33.02 / test_psnr≈34.68`，进一步把 prior block 换成 HIN + Channel Attention residual block 后提升到 `val_psnr≈34.8 / test_psnr≈36.6`，已经超过当前 DGUNet baseline（约 `val_psnr≈34.08 / test_psnr≈35.92`）。  
已排除或暂时不优先的方向：

1. 不是简单容量不足。
2. 不是 stage 数不足。
3. 不是普通 loss 权重没扫好。
4. 简单空间交互不能解决问题。
5. 当前隐式物理场 `g` 直接作为显式梯度步也没有带来收益。
6. 中间 stage reconstruction supervision 即使降到 `0.02` 也会降低 SAM-lite 版本表现，先不继续扫。
7. DGUNet 风格 learnable GDM pre-step 在当前 SAM+prior 框架下略降，说明不能直接照搬 image-domain 物理步。
8. Rain100H 当前协议下，augmentation、edge loss 和 gated SAM image update 都没有追回差距，暂不作为主线。
9. High-pass degradation encoder 有小幅收益但不够稳定，暂不保留实现。

当前有效方向：

1. DGUNet 风格的 stage image/feature feedback 明显有效，是目前最大单次提升。
2. 在 SAM-lite 前加入轻量 U-Net prior 有效，说明 CURE 仍缺多尺度图像先验。
3. 更深 U-Net prior 需要 residual/scale 限幅，否则中后期可能 NaN。
4. HIN + Channel Attention residual prior block 显著有效，是当前最大突破点。
5. Rain100H 当前协议下，将 `fx/fy/fg/fsam` feature projection 替换为 HIN/CA block 小幅提升 PSNR，并使 test SSIM 超过 DGUNet。
6. 在 Tiny U-Net prior 内部加入由退化状态 `d` 驱动的 SFT 调制，是 Rain100H 上目前最有效的追平 DGUNet gap 方向。

但是值得注意的是，之前有两次比较大的提升，一是将1x1卷积改为3x3卷积，二是引入了隐式物理场 `g`取代显式梯度步y-x。这说明 CURE 的核心改进点可能在于更有效的特征交互和更合理的 unfolding 轨迹，而不是单纯增加容量或监督。

**当前推荐配置**

- 模型：`cure_sam_unet`
- 配置：`configs/derain_cure.json`
- 关键参数：`stages=6`, `d_dim=16`, `feat_dim=32`, `h_dim=64`, `lambda_step=0.01`, `lambda_stage_rec=0.0`, `unet_prior_depth=2`, `unet_prior_init_scale=0.1`, `unet_prior_max_scale=0.2`, `unet_prior_delta_bound=1.0`, `unet_prior_block_type=hinca`
- 当前结果：`val_psnr≈34.8`, `test_psnr≈36.6`

**Rain100H 当前协议推荐配置**

- 配置：`configs/derain_cure_rain100h.json`
- 关键参数：`stages=6`, `d_dim=16`, `feat_dim=32`, `h_dim=64`, `feature_block_type=hinca`, `dc_field_type=implicit`, `unet_prior_depth=2`, `unet_prior_block_type=hinca`, `unet_prior_condition_type=sft`, `unet_prior_sft_hidden_dim=32`, `lambda_step=0.01`, `lambda_stage_rec=0.0`
- 当前结果：`val_psnr=25.52`, `test_psnr=27.14`, `test_ssim=0.8218`
- 对比 DGUNet：test PSNR 基本追平 `27.17`，仅低 `0.03 dB`；test SSIM 高于 DGUNet 的 `0.812`。
