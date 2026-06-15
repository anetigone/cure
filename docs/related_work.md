**本地代码观察**

DGUNet 的核心可借鉴点在 [models/dgunet.py](G:/Documents/GitHub/cure/models/dgunet.py:111)：

- `SAM`：每个 stage 输出图像和 feature，作为下一 stage 的输入。
- `CSFF`：encoder/decoder 的跨阶段特征融合，在 [UNetConvBlock](G:/Documents/GitHub/cure/models/dgunet.py:182) 里通过 `csff_enc + csff_dec` 调制当前层。
- `mergeblock`：把上一阶段 bridge feature 做子空间投影后再融合，属于更强的 stage-to-stage feature transfer。
- `GDM`：`x - r * phit(phi(x)-y)` 这种 learnable gradient descent step 有解释性，但你们已有消融显示直接加到 CURE 里会略降。

AirNet 的核心在 [models/airnet.py](G:/Documents/GitHub/cure/models/airnet.py:39)：

- `CBDE/MoCo`：用对比学习学退化 embedding。
- `inter`：不是只作为全局 token，而是保留 feature map，用于 restoration network。
- `DGM = DCN + SFT`：通过 deformable conv 和 spatial feature transform 把退化信息注入恢复网络。
- 但当前实现里如果没有 `mmcv`，`DegradationAwareConv` 会退化成普通 conv，所以真正有效的可能主要是 SFT/退化 feature，而不是 DCN。

CURE 当前已经吸收了一部分正确方向：[models/cure.py](G:/Documents/GitHub/cure/models/cure.py:93)

- `ImplicitPhysicsField`：用 `x,y,residual,d` 生成隐式 data-consistency field。
- `DegradEncoder + DegradUpdate`：退化状态随 unfolding 过程更新。
- `SAMLite + sam_feedback`：已经实现跨 stage feedback。
- `TinyUNetPrior + HINCAConvBlock`：本地消融显示这是最大提升点。

你的 [docs/ablation_info.md](G:/Documents/GitHub/cure/docs/ablation_info.md:13) 也很有价值：SAM-lite 大约 +1 dB；Tiny U-Net prior 继续提升；HIN + CA prior block 提到 `test_psnr≈36.6`；而 DGUNet 风格 GDM pre-step 略降。

**Related Work 脉络**

1. **多阶段/跨阶段信息传递**

最相关的是 [MPRNet: Multi-Stage Progressive Image Restoration](https://arxiv.org/abs/2102.02808)。它强调多阶段渐进恢复、Supervised Attention Module，以及 stage 间 sequential/lateral information exchange。DGUNet 很大程度延续了这条线，但把它嵌进 PGD unfolding。

[DGUNet: Deep Generalized Unfolding Networks for Image Restoration](https://arxiv.org/abs/2204.13348) 更贴近你们：它提出 gradient estimation strategy 来替代固定退化模型，并设计 inter-stage information pathways，解决 unfolded stages 之间信息损失问题。这和 CURE 的核心 claim 很近：不是固定物理模型，而是学习退化相关的更新方向。

可借鉴：不要只传 `sam_feedback` 一个同尺度 hidden feature。可以试一个 **CURE-CSFF**：把每个 stage 的多尺度 prior encoder skips 存下来，下一 stage 的 prior block 用 FiLM/SFT/加性融合调制，而不是只在 `u` 里拼一个 feedback。

2. **退化估计 / 退化表示**

PromptIR 是很重要的参照：[PromptIR: Prompting for All-in-One Blind Image Restoration](https://arxiv.org/abs/2306.13090)。它用 learnable prompts 编码 degradation-specific 信息，再动态引导 restoration network。它的启发是：退化状态不一定只是一张 dense map，也可以是一组可解释/可分配的 prompt tokens。

DA-CLIP 也值得引用：[Controlling Vision-Language Models for Multi-Task Image Restoration](https://arxiv.org/abs/2310.01018)。它把 degradation feature 与 restoration network 通过 cross-attention 结合，并能输出退化类别/特征。对你们来说，不一定要引入 CLIP，但“退化特征作为控制信号，而不是单纯拼接特征”值得借鉴。

NDR 更贴近你们的 `d`：[Neural Degradation Representation Learning for All-In-One Image Restoration](https://arxiv.org/abs/2310.12848)。它把 degradation representation 看成类似 neural dictionary 的可组合退化基，再通过 query/injection module 使用。这个方向可以启发 CURE 把 `d` 从普通 feature map 改成 **K 个 degradation basis + per-pixel mixing weights**。

3. **统一恢复 / all-in-one weather restoration**

[TransWeather](https://arxiv.org/abs/2111.14813) 用 weather type embeddings 引导 decoder，算是早期 all-in-one adverse weather 代表。它说明一个很朴素但有效的点：即使不显式分类，恢复网络也需要一个 degradation-aware conditioning channel。

较新的方向里，[Contrastive Prompt Learning](https://arxiv.org/abs/2504.09973) 和 [SLER-IR](https://arxiv.org/abs/2603.05940) 都在强调：all-in-one restoration 的瓶颈是退化表示冗余、任务边界不清、不同层需要不同专家/控制。尤其 SLER-IR 的 “layer-wise expert routing” 对 CURE 很有启发：不同 unfolding stage 可能不应该共享同一种退化注入方式。

**已验证和后续方向**

1. **Degradation SFT：已验证有效**
   
   已在 `configs/derain_cure_rain100h.json` 中实现：把 AirNet 的退化注入思路加到 CURE prior 里，在 HIN/CA Tiny U-Net prior 的 encoder、bottleneck、decoder feature 上用 `d` 生成轻量 SFT 调制。Rain100H 当前协议结果为 `val_psnr=25.52`, `test_psnr=27.14`, `test_ssim=0.8218`，基本追平 DGUNet 的 `test_psnr=27.17`，并明显超过 DGUNet 的 `test_ssim=0.812`。

2. **CURE-CSFF：跨 stage 多尺度特征传递**
   
   从 DGUNet/MPRNet 借鉴，但不要照搬 GDM。把 `TinyUNetPrior` 的 encoder skip features 暴露出来，下一 stage 用上一 stage 的 skips 调制当前 prior。形式可以先简单：
   `cur = cur + alpha * Conv(prev_skip)` 或 FiLM：`cur * sigmoid(gamma(prev)) + beta(prev)`。

3. **Stage-wise degradation token**
   
   现在 `d` 是 dense map 并逐步更新。可以加一个全局 token `d_global = GAP(d)`，每个 stage 产生不同的 scale/bias 或 prompt。对应 PromptIR/NDR 这条线，成本很低。

4. **退化对比约束作为弱辅助，不要一开始重压**
   
   AirNet 的 MoCo 思路可以借鉴，但在 Rain100L 单退化上收益可能有限。更适合多退化训练。可以先做轻量版本：对 batch 内不同增强/不同雨强 patch 的 `d_global` 做 contrastive 或 clustering regularization，权重小一点，比如 `0.01` 起。
