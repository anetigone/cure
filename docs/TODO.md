# TODO - 方法 <=> 代码差异

## 已对齐

- [x] `H_phi(y)` - `HiddenStateEncoder` 从观测图像生成可训练初始 hidden state。
- [x] `E_phi(y)` - `DegradationTokenEncoder` 已从固定统计量改为统计量 + 图像特征的可训练编码器。
- [x] `u_k` - 每个 stage 使用独立的 `F_x`、`F_y`、`F_g` 构建 `Concat(F_x(x_k), F_y(y), F_g(g_k), d_k)`。
- [x] `Psi_theta(u_k, d_k)` - `A_k` 和 `Delta_k` 已由 pooled `u_k` 与 `d_k` 共同生成。
- [x] `C_k h_{k+1}` / `D_k u_k` - 输出更新显式拆分 hidden state 与 input state 投影。
- [x] `Q_phi(x_{k+1}, x_k, y, d_k)` - 退化状态更新显式接收下一步图像、当前图像、观测图像和 step magnitude。
- [x] `L_dc` - `restoration_loss()` 已提供可选 data-consistency loss 接口，默认关闭。

## 仍可改进

- [ ] `FixedFieldModel` 消融仍是固定 `x - y` 残差；若要更贴近论文消融，可增加 `plain_cnn_field`，即用普通 CNN 特征替代 degradation-conditioned implicit field。
- [ ] 目前 `B_k`、`C_k`、`D_k` 是 learned projection 形式，不是逐样本完全动态生成的矩阵；如果要更强地贴近公式，可让这些投影也由 `Psi_theta(u_k, d_k)` 生成 gate 或 scale。
- [ ] `L_dc` 现在只提供接口，还没有接入具体可微 synthetic degradation operator；需要在高斯噪声、模糊、SR 等任务里单独实现。

## 实验检查清单

- [ ] 单退化实验：高斯噪声。
- [ ] 单退化实验：模糊。
- [ ] `ImplicitFieldModel` vs `FixedFieldModel` 消融。
- [ ] `lambda_step` 扫参：建议先试 `0`、`0.001`、`0.01`。
- [ ] stage 数扫参：建议先试 `3`、`5`、`7`。
- [ ] 若 PSNR 仍卡住，记录每个 stage 的 `x_k` PSNR、step norm、field norm、`d_k` drift、`a_bar` 和 `b_bar` 分布。
