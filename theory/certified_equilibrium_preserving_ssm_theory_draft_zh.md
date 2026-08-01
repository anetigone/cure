# 经认证的保平衡时间尺度选择性状态空间求解器

## 理论优先草稿

本文档为一类特定的学习型迭代求解器发展一套聚焦的理论。它并不声称循环推理(recurrent inference)、学习型优化器(learned optimizers)、不动点加速(fixed-point acceleration)、状态空间分析(state-space analysis)或精确零阶保持(zero-order-hold)离散化本身是新颖的。其预期贡献在于以下组合:

1. 一个循环残差滤波器,其稳态作用与所选时间尺度无关;
2. 一种精确的保平衡参数化,其中状态空间记忆仅贡献一个暂态修正项;
3. 针对完整非线性切换反馈环路的统一 Lyapunov/IQC 证书;
4. 针对连续容许时间尺度选择器集合的有限验证原理;以及
5. 将经认证的收敛性与真正的加速分离开来的收敛速率比较。

核心设计原则是:

> 复原算子决定"解是什么"。状态空间记忆改变求解器"如何趋近该解",但不被允许移动该解。

因此,面向论文的术语应当是 **时间尺度选择性的(time-scale-selective)** 或 **Delta 选择性状态空间求解器(Delta-selective state-space solver)**。它不应被描述为涵盖所有选择性状态空间模型:本理论选择的是记忆时间尺度,而更一般的选择性 SSM 还可能改变其输入、输出和状态矩阵。

---

## 1. 问题设定

设 \(\mathcal X\simeq\mathbb R^n\) 为图像的有限维实 Hilbert 空间,设 \(\mathcal H\simeq\mathbb R^r\) 为有限维记忆空间,并设 \(\mathcal Y\) 为赋范观测空间。固定一个观测 \(y\in\mathcal Y\)。

一个学习型或基于模型的复原算子是

\[
G_{\theta,y}:\mathcal X\to\mathcal X.
\]

其残差为

\[
u_{\theta,y}(x)
=
x-G_{\theta,y}(x).
\]

学习到的平衡集为

\[
\mathcal S_\theta(y)
=
\operatorname{Fix}(G_{\theta,y})
=
\{x\in\mathcal X:u_{\theta,y}(x)=0\}.
\]

本理论的大部分仅需要一个连续的新息场(innovation field)

\[
u_y:\mathcal X\to\mathcal X
\]

且其零集非空

\[
\operatorname{zer}(u_y)
=
\{x\in\mathcal X:u_y(x)=0\}.
\]

不动点残差 \(x-G_{\theta,y}(x)\)、物理上的正规方程残差,以及复原能量的梯度,都是其特例。

求解器用持久的记忆状态来增广图像:

\[
z_k=(h_k,x_k)\in\mathcal Z
:=
\mathcal H\times\mathcal X.
\]

其循环转移为

\[
\begin{aligned}
h_{k+1}
&=
A_{\xi_k}h_k+B_{\xi_k}u_y(x_k),
\\
p_k
&=
C_{\xi_k}h_{k+1}+D_{\xi_k}u_y(x_k),
\\
x_{k+1}
&=
x_k-\eta p_k,
\qquad \eta>0,
\end{aligned}
\tag{1}
\]

其中选择器可以依赖于当前状态和观测:

\[
\xi_k=\sigma_\theta(h_k,x_k;y)\in\Xi.
\]

方程 (1) 每次迭代对新息场做一次调用。记忆是求解器状态的一部分,而非空间 token 扫描。

### 1.1 三个不同的正确性问题

本理论区分三类陈述:

1. **保平衡:** 循环记忆既不引入新的图像平衡点,也不移除任何期望的图像平衡点;
2. **动力学收敛:** 完整状态 \((h_k,x_k)\) 收敛到一个平衡点;以及
3. **复原正确性:** 学习复原算子的平衡点接近期望的干净图像。

只有前两者可以从求解器构造中推出。第三者还依赖于建模、数据、训练和可辨识性。

若 \(x_\theta^\star(y)\) 是求解器选中的学习平衡点,而 \(x^\dagger(y)\) 是期望的干净目标,则

\[
\|x_k-x^\dagger(y)\|
\leq
\|x_k-x_\theta^\star(y)\|
+
\|x_\theta^\star(y)-x^\dagger(y)\|.
\tag{2}
\]

第一项是优化误差。第二项是平衡点建模偏差。增加求解器步数可以减小第一项,但不能减小第二项。

---

## 2. 一般稳态刻画

在专门讨论 ZOH 状态空间模型之前,我们先刻画一般循环残差滤波器 (1) 的平衡点。

### 假设 1:容许循环族

对每个 \(\xi\in\Xi\):

1. \(A_\xi:\mathcal H\to\mathcal H\)、\(B_\xi:\mathcal X\to\mathcal H\)、\(C_\xi:\mathcal H\to\mathcal X\) 以及 \(D_\xi:\mathcal X\to\mathcal X\) 均为线性的;
2. \(I-A_\xi\) 可逆;以及
3. 选择器 \(\sigma_\theta\) 在所考虑的每个状态下均有定义。

定义稳态记忆增益和稳态读出增益

\[
L_\xi
:=
(I-A_\xi)^{-1}B_\xi,
\tag{3}
\]

\[
K_\xi
:=
D_\xi+C_\xi L_\xi.
\tag{4}
\]

### 定理 1:精确不动点刻画

用 \(T_y\) 记 (1) 中的完整转移。一个状态 \(z=(h,x)\) 是 \(T_y\) 的不动点,当且仅当在

\[
\xi=\sigma_\theta(h,x;y)
\]

下满足

\[
h=L_\xi u_y(x)
\tag{5}
\]

且

\[
K_\xi u_y(x)=0.
\tag{6}
\]

等价地,

\[
\operatorname{Fix}(T_y)
=
\left\{
(h,x):
\begin{array}{l}
\xi=\sigma_\theta(h,x;y),\\
h=L_\xi u_y(x),\\
K_\xi u_y(x)=0
\end{array}
\right\}.
\tag{7}
\]

#### 证明

在不动点处,记忆方程给出

\[
h=A_\xi h+B_\xi u_y(x),
\]

因此

\[
(I-A_\xi)h=B_\xi u_y(x).
\]

\(I-A_\xi\) 的可逆性给出 (5)。由于 \(\eta>0\),图像是不动点当且仅当 \(p=0\)。将 (5) 代入读出式给出

\[
p
=
C_\xi L_\xi u_y(x)+D_\xi u_y(x)
=
K_\xi u_y(x),
\]

由此证明 (6)。反推论证证明充分性。
\(\square\)

### 定义 1:与选择器无关的稳态透明性

称该循环族以增益 \(K_0\) 稳态透明,若

\[
K_\xi=K_0,
\qquad
\forall\xi\in\Xi.
\tag{8}
\]

这恰好是"选择器不改变稳态残差映射"的条件。

常数 DC 增益不应与保根性混淆。它更强:只要每个 \(K_\xi\) 是单射的,不同的增益 \(K_\xi\) 仍可保持相同的根。常数 DC 增益额外地使稳态尺度与所选循环动力学无关。

### 推论 1.1:精确保根性

假设每个容许稳态读出都是单射的:

\[
\ker K_\xi=\{0\},
\qquad
\forall\xi\in\Xi.
\tag{9}
\]

则

\[
\boxed{
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{zer}(u_y).
}
\tag{10}
\]

特别地,若 \(u_y(x)=x-G_{\theta,y}(x)\),则

\[
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{Fix}(G_{\theta,y}).
\tag{11}
\]

#### 证明

若 \((h,x)\) 是不动点,则 (6) 与单射性推出 \(u_y(x)=0\),再由 (5) 得 \(h=0\)。反之,若 \(u_y(x)=0\),则 \(h=0\) 使记忆和图像方程在每个选择器取值下均平稳。
\(\square\)

### 2.1 定量的限制单射性

为鲁棒性,以余量(margin)取代定性单射性是有益的。设 \(\Omega_y\subseteq\mathcal Z\) 为感兴趣的状态区域,定义所达新息集

\[
\mathcal U_y
:=
\{u_y(x):(h,x)\in\Omega_y\}.
\]

假设

\[
\|K_\xi v\|
\geq
\kappa_K\|v\|,
\qquad
\forall v\in\mathcal U_y,\quad
\forall\xi\in\Xi,
\tag{12}
\]

对某个 \(\kappa_K>0\) 成立。

此条件既排除伪根,又定量地刻画稳态读出暴露非零新息的强度。

### 命题 1:全残差的近似平衡界

在任意状态 \(z=(h,x)\in\Omega_y\) 处,令

\[
\begin{aligned}
h^+&=A_\xi h+B_\xi u_y(x),\\
x^+&=x-\eta\bigl(C_\xi h^++D_\xi u_y(x)\bigr),
\end{aligned}
\]

其中 \(\xi=\sigma_\theta(h,x;y)\)。定义完整不动点残差的两个块:

\[
r_h=h^+-h,
\qquad
r_x=x^+-x.
\tag{13}
\]

假设 (12) 成立,且

\[
\beta_r
:=
\sup_{\xi\in\Xi}
\left\|
C_\xi A_\xi(I-A_\xi)^{-1}
\right\|
<\infty.
\tag{14}
\]

则

\[
\boxed{
\|u_y(x)\|
\leq
\frac{1}{\kappa_K}
\left(
\frac{\|r_x\|}{\eta}
+
\beta_r\|r_h\|
\right).
}
\tag{15}
\]

#### 证明

记忆残差满足

\[
(I-A_\xi)h=B_\xi u_y(x)-r_h,
\]

故

\[
h=L_\xi u_y(x)-(I-A_\xi)^{-1}r_h.
\]

因此,

\[
h^+
=
h+r_h
=
L_\xi u_y(x)
-
A_\xi(I-A_\xi)^{-1}r_h.
\]

于是读出式满足

\[
p
=
K_\xi u_y(x)
-
C_\xi A_\xi(I-A_\xi)^{-1}r_h.
\]

由于 \(r_x=-\eta p\),限制单射性与三角不等式给出 (15)。
\(\square\)

命题 1 解释了为何单独的 \(p_k\) 不是有效的停机证书。非零新息可以暂时地与未平衡的记忆状态相消。完整残差 \((r_h,r_x)\) 是必需的。

若新息还满足误差界

\[
\operatorname{dist}
\bigl(x,\operatorname{zer}(u_y)\bigr)
\leq
\kappa_u\|u_y(x)\|,
\tag{16}
\]

则 (15) 立即成为一个到解的距离证书。

---

## 3. DC 归一化的时间尺度选择性 ZOH 记忆

我们现在构造一个循环族,其稳态记忆增益自动地与所选时间尺度无关。

### 3.1 标量时间尺度选择

考虑稳定的连续时间记忆系统

\[
\dot h(t)=-\Lambda h(t)+Bu,
\tag{17}
\]

其中

\[
\operatorname{Re}\lambda_i(\Lambda)>0.
\tag{18}
\]

对长度为 \(\delta>0\) 的区间上的零阶保持输入,精确离散化为

\[
h^+
=
A_\delta h+B_\delta u,
\tag{19}
\]

其中

\[
A_\delta=e^{-\delta\Lambda},
\tag{20}
\]

\[
B_\delta
=
\int_0^\delta e^{-t\Lambda}B\,dt
=
(I-A_\delta)\Lambda^{-1}B.
\tag{21}
\]

通篇假设

\[
0<\delta_{\min}
\leq
\delta_k
\leq
\delta_{\max}
<\infty.
\tag{22}
\]

下界是本质性的。若 \(\delta=0\),则 \(A_0=I\) 且 \(B_0=0\);记忆可能冻结在任意值并产生额外的平衡点。

由于 (18) 和 \(\delta>0\) 推出 \(1\notin\sigma(A_\delta)\),\(I-A_\delta\) 可逆。此外,

\[
\boxed{
(I-A_\delta)^{-1}B_\delta
=
\Lambda^{-1}B,
}
\tag{23}
\]

它与 \(\delta\) 无关。

方程 (23),而非孤立的 ZOH,才是平衡理论所用的结构性质:精确 ZOH 绑定(tying)自动地在所有容许时间尺度上保持稳态记忆增益。

### 3.2 逐通道时间尺度选择

一种常见的 SSM 参数化为每个记忆通道选择一个有效时间尺度。令

\[
\Lambda
=
\operatorname{diag}(\lambda_1,\ldots,\lambda_r),
\qquad
\lambda_i>0,
\]

\[
\Delta
=
\operatorname{diag}(\delta_1,\ldots,\delta_r),
\qquad
0<\delta_{i,\min}\leq\delta_i\leq\delta_{i,\max}.
\]

由于 \(\Delta\) 与 \(\Lambda\) 可交换,定义

\[
A_\Delta=e^{-\Delta\Lambda},
\tag{24}
\]

\[
B_\Delta=(I-A_\Delta)\Lambda^{-1}B.
\tag{25}
\]

则恒等式

\[
(I-A_\Delta)^{-1}B_\Delta
=
\Lambda^{-1}B
\tag{26}
\]

继续成立。

对于不可交换的矩阵值选择器,(25) 必须作为显式参数绑定处理,而不能从标量 ZOH 公式推得。因此本理论使用标量或可交换对角时间尺度选择。

### 定义 2:DC 归一化 ZOH 读出

固定一个期望的稳态读出 \(K_0:\mathcal X\to\mathcal X\),并令

\[
D
=
K_0-C\Lambda^{-1}B.
\tag{27}
\]

最强且最简单的选择是

\[
\boxed{K_0=I.}
\tag{28}
\]

由 (27),有效方向变为

\[
\boxed{
p_k
=
K_0u_y(x_k)
+
C\left(
h_{k+1}-\Lambda^{-1}Bu_y(x_k)
\right).
}
\tag{29}
\]

第二项恰好是一个暂态修正项。在稳态时它消失,读出退化为 \(K_0u_y(x)\)。

### 定理 2:任意时间尺度选择下的保平衡性

考虑

\[
\begin{aligned}
h_{k+1}
&=
A_{\Delta_k}h_k+B_{\Delta_k}u_y(x_k),
\\
p_k
&=
Ch_{k+1}
+
\left(K_0-C\Lambda^{-1}B\right)u_y(x_k),
\\
x_{k+1}
&=
x_k-\eta p_k,
\end{aligned}
\tag{30}
\]

其中 \(\eta>0\),\(\Lambda\) 的每个对角元均为正,每个选定的时间尺度满足严格正的紧致界,且 \(\Delta_k\) 可以是任意依赖状态和观测的容许选择器。

若 \(K_0\) 单射,则

\[
\boxed{
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{zer}(u_y).
}
\tag{31}
\]

对归一化选择 \(K_0=I\),

\[
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{Fix}(G_{\theta,y})
\]

只要 \(u_y=I-G_{\theta,y}\)。

#### 证明

恒等式 (26) 给出

\[
L_\Delta
=
(I-A_\Delta)^{-1}B_\Delta
=
\Lambda^{-1}B
\]

对每个容许选择器成立。故

\[
K_\Delta
=
D+CL_\Delta
=
K_0.
\]

结论由推论 1.1 得到。
\(\square\)

### 3.3 该定理说了什么、没说什么

该定理证明时间尺度选择不能移动不动点。它没有证明:

- 迭代会到达一个不动点;
- 学习得到的不动点等于未知的干净图像;
- 每个容许选择器都是快的;或
- ZOH 是唯一可能的常数 DC 增益构造。

其他循环架构若被约束为具有单射或常数的稳态读出,也能保平衡。ZOH 之所以有用,是因为它在暂态极点 \(A_\Delta\) 与输入映射 \(B_\Delta\) 之间提供了简单的精确绑定。

若 \(B\) 和 \(C\) 也被选择,则可通过强制

\[
D_\xi+C_\xi\Lambda^{-1}B_\xi
\equiv
K_0.
\tag{32}
\]

来维持平衡透明性。该扩展超出了下面分析的最小架构。

---

## 4. 复原算子及其残差几何

记忆构造保持了 \(u_y\) 的零集。收敛需要新息场的额外几何条件。

### 命题 2:收缩复原映射的残差界

假设 \(G_{\theta,y}\) 在一个非空闭不变集 \(\mathcal D_y\subseteq\mathcal X\) 上是 \(q_G\)-收缩:

\[
\|G_{\theta,y}(x)-G_{\theta,y}(x')\|
\leq
q_G\|x-x'\|,
\qquad
0\leq q_G<1.
\tag{33}
\]

则 \(G_{\theta,y}\) 在 \(\mathcal D_y\) 中有唯一不动点 \(x^\star\)。对

\[
u_y(x)=x-G_{\theta,y}(x),
\qquad
e=x-x^\star,
\qquad
w=u_y(x),
\]

有

\[
(1-q_G)\|e\|
\leq
\|w\|
\leq
(1+q_G)\|e\|.
\tag{34}
\]

进一步,

\[
\boxed{
q_G^2\|e\|^2-\|e-w\|^2\geq0.
}
\tag{35}
\]

#### 证明

由于

\[
e-w
=
G_{\theta,y}(x)-G_{\theta,y}(x^\star),
\]

(35) 直接由收缩性得到。(34) 中的两个不等式由三角不等式和反向三角不等式得到。
\(\square\)

方程 (34) 提供了误差界 (16),其中

\[
\kappa_u=\frac{1}{1-q_G}.
\]

### 替代的新息类

除了假设收缩映射的 \(u_y=I-G_{\theta,y}\),也可以假设,相对于唯一零点 \(x^\star\),

\[
\langle e,w\rangle
\geq
m\|e\|^2,
\qquad
m>0,
\tag{36}
\]

且

\[
\|w\|
\leq
L\|e\|.
\tag{37}
\]

这是锚定于零点的强单调性和 Lipschitz 条件。对一般的强单调 Lipschitz 算子,(36) 和 (37) 应作为分离的二次约束使用。绝不可在不加验证额外结构的情况下,静默地用更强的 cocoercive 或梯度扇区 IQC 取代它们。

---

## 5. 完整动力学作为切换 Lur'e 系统

固定 \(u_y\) 的唯一零点 \(x^\star\),定义

\[
e_k=x_k-x^\star,
\qquad
w_k=u_y(x^\star+e_k).
\]

令

\[
s_k
=
\begin{bmatrix}
h_k\\
e_k
\end{bmatrix}.
\tag{38}
\]

对容许选择器 \(\Delta\),定义

\[
\bar A_\Delta
=
\begin{bmatrix}
A_\Delta & 0\\
-\eta CA_\Delta & I
\end{bmatrix},
\tag{39}
\]

\[
\bar B_\Delta
=
\begin{bmatrix}
B_\Delta\\
-\eta(CB_\Delta+D)
\end{bmatrix}.
\tag{40}
\]

则完整非线性迭代为

\[
\boxed{
s_{k+1}
=
\bar A_{\Delta_k}s_k
+
\bar B_{\Delta_k}w_k,
\qquad
w_k=u_y(x^\star+e_k).
}
\tag{41}
\]

这是一个切换 Lur'e 系统:一个依赖选择器的线性状态空间系统,与一个静态非线性新息场构成反馈。

当 \(u_y\) 为非线性时,单独把 \(\bar A_\Delta\) 称为闭环矩阵是不正确的。对 \(w_k\) 的反馈约束是动力学本质的一部分。

### 5.1 逐点二次约束

令

\[
\zeta
=
\begin{bmatrix}
s\\
w
\end{bmatrix}.
\]

定义

\[
E
=
\begin{bmatrix}
0_{\mathcal X\times\mathcal H} & I_{\mathcal X}
\end{bmatrix},
\qquad e=Es,
\]

并设 \(R\) 为满足

\[
R\zeta
=
\begin{bmatrix}
e\\
w
\end{bmatrix}.
\tag{42}
\]

的线性映射。

假设每个容许新息满足二次约束

\[
\begin{bmatrix}
e\\w
\end{bmatrix}^{\!T}
Q_j
\begin{bmatrix}
e\\w
\end{bmatrix}
\geq0,
\qquad
j=1,\ldots,J.
\tag{43}
\]

对 \(q_G\)-收缩复原映射,(35) 对应

\[
Q_G
=
\begin{bmatrix}
(q_G^2-1)I & I\\
I & -I
\end{bmatrix}.
\tag{44}
\]

对 (36) 和 (37),安全的分离约束为

\[
Q_m
=
\begin{bmatrix}
-mI & \tfrac12 I\\
\tfrac12 I & 0
\end{bmatrix},
\tag{45}
\]

\[
Q_L
=
\begin{bmatrix}
L^2I & 0\\
0 & -I
\end{bmatrix}.
\tag{46}
\]

### 定理 3:任意容许选择下的统一收敛

令

\[
H_\Delta
:=
\begin{bmatrix}
\bar A_\Delta & \bar B_\Delta
\end{bmatrix},
\qquad
J_s
:=
\begin{bmatrix}
I_{r+n} & 0
\end{bmatrix},
\]

其中 \(J_s\zeta=s\)。假设存在与 \(\Delta\) 无关的

\[
P\succ0,
\qquad
0\leq\rho<1,
\qquad
\tau_j\geq0,
\]

使得

\[
\boxed{
H_\Delta^TPH_\Delta
-
\rho^2J_s^TPJ_s
+
\sum_{j=1}^J
\tau_jR^TQ_jR
\preceq0
}
\tag{47}
\]

对每个容许 \(\Delta\) 成立。

则对每个容许选择器序列,包括任意依赖状态或不连续的序列,

\[
\|s_{k+1}\|_P
\leq
\rho\|s_k\|_P,
\tag{48}
\]

进而

\[
\boxed{
\|s_k\|_P
\leq
\rho^k\|s_0\|_P.
}
\tag{49}
\]

结合定理 2,完整状态收敛到

\[
(h_k,x_k)\to(0,x^\star).
\]

#### 证明

将 (47) 作用于

\[
\zeta_k
=
\begin{bmatrix}
s_k\\
w_k
\end{bmatrix}.
\]

由于 \(s_{k+1}=H_{\Delta_k}\zeta_k\),

\[
\|s_{k+1}\|_P^2
-
\rho^2\|s_k\|_P^2
+
\sum_{j=1}^J
\tau_j
\begin{bmatrix}
e_k\\w_k
\end{bmatrix}^{\!T}
Q_j
\begin{bmatrix}
e_k\\w_k
\end{bmatrix}
\leq0.
\]

每个二次约束项非负,故

\[
\|s_{k+1}\|_P^2
\leq
\rho^2\|s_k\|_P^2.
\]

迭代给出 (49)。
\(\square\)

### 5.2 局部证书与不变区域

若二次约束仅在 \(x^\star\) 的邻域 \(\mathcal N_y\) 上成立,则定理 3 是局部的。还必须证明完整轨迹保持在认证区域内。

一个方便的充分构造是椭球

\[
\mathcal E_c
=
\{s:s^TPs\leq c\}
\]

使得

\[
\pi_x\mathcal E_c
\subseteq
\mathcal N_y.
\]

不等式 (48) 使 \(\mathcal E_c\) 对每个容许选择器前向不变。没有这种不变性论证,采样的局部雅可比或 IQC 证据就不是统一收敛定理。

### 5.3 冻结稳定性不是切换稳定性

对线性新息

\[
w_k=Qe_k,
\qquad
Q=Q^T\succ0,
\]

以及一个模态 \(\lambda\in\sigma(Q)\),可分离状态空间参数给出模态矩阵

\[
M_\Delta(\lambda)
=
\begin{bmatrix}
A_\Delta & B_\Delta\lambda\\
-\eta CA_\Delta
&
I-\eta(CB_\Delta+D)\lambda
\end{bmatrix}.
\tag{50}
\]

对固定的 \(\Delta\),条件

\[
\sup_{\lambda\in\sigma(Q)}
\rho\bigl(M_\Delta(\lambda)\bigr)<1
\tag{51}
\]

是冻结线性迭代的精确渐近稳定性条件。

当 \(\Delta_k\) 切换时它不充分。单独 Schur 的矩阵可能有不稳定的乘积。任意选择需要联合谱半径界或共同证书,例如

\[
M_\Delta(\lambda)^TPM_\Delta(\lambda)
\preceq
\gamma^2P
\tag{52}
\]

在相关 \((\lambda,\Delta)\) 上一致成立。

---

## 6. 连续选择器集合的有限认证

条件 (47) 是一族半无穷矩阵不等式。选择器取值的有限网格给出数值证据但不是证明。ZOH 参数化允许在重要情形下严格地有限约简。

假设

\[
\Lambda
=
\operatorname{diag}(\lambda_1,\ldots,\lambda_r),
\qquad
\lambda_i>0,
\]

以及独立的逐通道界

\[
\delta_i\in
[\delta_{i,\min},\delta_{i,\max}].
\]

定义

\[
a_i=e^{-\lambda_i\delta_i},
\]

故

\[
\underline a_i
:=
e^{-\lambda_i\delta_{i,\max}}
\leq
a_i
\leq
e^{-\lambda_i\delta_{i,\min}}
=:
\overline a_i.
\tag{53}
\]

容许极点向量位于超长方体

\[
\mathcal A
=
\prod_{i=1}^r
[\underline a_i,\overline a_i].
\tag{54}
\]

令

\[
A(a)=\operatorname{diag}(a_1,\ldots,a_r).
\]

由于

\[
B(a)
=
(I-A(a))\Lambda^{-1}B,
\tag{55}
\]

完整矩阵

\[
H(a)
=
\begin{bmatrix}
\bar A(a)&\bar B(a)
\end{bmatrix}
\tag{56}
\]

关于 \(a\) 是仿射的。

令 \(\operatorname{vert}(\mathcal A)\) 表示 \(\mathcal A\) 的 \(2^r\) 个顶点。

### 定理 4:独立极点区间的精确顶点约简

固定架构矩阵、\(\rho\)、\(P\succ0\) 以及 IQC 乘子。定义

\[
\mathcal L(a)
:=
H(a)^TPH(a)
-
\rho^2J_s^TPJ_s
+
\sum_{j=1}^J\tau_jR^TQ_jR.
\tag{57}
\]

则

\[
\boxed{
\mathcal L(a)\preceq0
\quad
\forall a\in\mathcal A
}
\tag{58}
\]

当且仅当

\[
\boxed{
\mathcal L(v)\preceq0
\quad
\forall v\in\operatorname{vert}(\mathcal A).
}
\tag{59}
\]

#### 证明

必要性立即成立,因为每个顶点都属于 \(\mathcal A\)。

对充分性,把任意 \(a\in\mathcal A\) 写成顶点的凸组合:

\[
a=\sum_v\theta_vv,
\qquad
\theta_v\geq0,
\qquad
\sum_v\theta_v=1.
\]

仿射性给出

\[
H(a)=\sum_v\theta_vH(v).
\]

映射 \(H\mapsto H^TPH\) 对 \(P\succeq0\) 是矩阵凸的,因为

\[
\sum_v\theta_vH(v)^TPH(v)
-
H(a)^TPH(a)
=
\sum_v\theta_v
\bigl(H(v)-H(a)\bigr)^TP
\bigl(H(v)-H(a)\bigr)
\succeq0.
\]

(57) 中其余所有项与 \(a\) 无关。因此

\[
\mathcal L(a)
\preceq
\sum_v\theta_v\mathcal L(v)
\preceq0.
\]

\(\square\)

### 6.1 共享选择器与保守外包络盒

若所有通道共享一个标量 \(\delta\),则

\[
a(\delta)
=
\left(
e^{-\lambda_1\delta},
\ldots,
e^{-\lambda_r\delta}
\right)
\]

在 \(\mathcal A\) 内描绘一条一维曲线。对整个盒做顶点验证仍是充分的,但通常是保守的,因为该盒包含共享标量选择器永远无法产生的极点组合。

若

\[
\Lambda=\lambda_hI
\]

且所有通道共享 \(\delta\),则 \(a=e^{-\lambda_h\delta}\) 是一个标量区间,检查其两个端点是精确的。

### 6.2 认证与综合

对固定架构和固定候选速率 \(\rho\),顶点条件是关于 \(P\) 和 IQC 乘子的线性矩阵不等式。最佳认证 \(\rho\) 可通过对一个 SDP 可行性问题做标量二分找到。

联合优化

\[
\Lambda,\ B,\ C,\ \eta,\ P,\ \rho
\]

通常是一个双线性或非线性矩阵不等式问题。特别地,系统矩阵与 Lyapunov 度量不能全部当作单个普通凸 SDP 的变量。

可辩护的策略包括:

1. 选择或学习架构,然后用 SDP 认证它;
2. 在架构更新与证书更新之间交替;
3. 在训练中使用可微充分条件罚函数,并在训练后运行精确证书;
4. 将 \(P\) 和 SSM 实现限制为结构化块;或
5. 使用专门的鲁棒控制 BMI 方法。

当独立选择的通道数很大时,\(2^r\) 是难以承受的。实用的可认证架构应把通道绑定成少数时间尺度组,使用共享标量选择器,或利用额外的块可分离性。

---

## 7. 稳定性不等于加速

定理 3 和 4 证明安全收敛。它们并不蕴含状态空间求解器比无记忆方法更快。加速必须相对于以下条件定义:

1. 同一新息预言机(oracle);
2. 每步相同的新息调用次数;以及
3. 一个显式基线速率。

### 定义 3:经认证的渐近加速

对算子类 \(\mathfrak U\),令 \(q_{\mathrm{base}}\) 为指定的单次查询无记忆基线的最坏情形渐近因子。若状态空间求解器有一个统一认证因子 \(\gamma_{\mathrm{SSM}}\) 满足

\[
\gamma_{\mathrm{SSM}}
<
q_{\mathrm{base}},
\tag{60}
\]

则称它在 \(\mathfrak U\) 上经认证地渐近更快。

范数等价常数影响有限时间界,但不影响此严格渐近分离。

### 定理 5:SPD 二次问题上的严格速率分离

考虑新息

\[
u(x)=Q(x-x^\star),
\qquad
\mu I\preceq Q\preceq LI,
\qquad
0<\mu<L.
\tag{61}
\]

最优定步长无记忆梯度迭代

\[
x_{k+1}=x_k-\alpha u(x_k)
\]

使用

\[
\alpha_{\mathrm{GD}}=\frac{2}{L+\mu}
\]

且最坏情形渐近因子为

\[
q_{\mathrm{GD}}
=
\frac{L-\mu}{L+\mu}
=
\frac{\kappa-1}{\kappa+1},
\qquad
\kappa=\frac{L}{\mu}.
\tag{62}
\]

现将归一化单极点 ZOH 求解器专门化为

\[
\Lambda^{-1}B=I,
\qquad
C=I,
\qquad
D=0,
\]

并使用满足

\[
A_\delta=\beta I.
\]

的固定容许时间尺度。

该极点可由 ZOH 参数化实现:对任意 \(\lambda_h>0\),取

\[
\Lambda=\lambda_hI,
\qquad
\delta=-\frac{\log\beta}{\lambda_h}>0,
\]

前提是容许选择器区间包含此固定值。

则

\[
h_{k+1}
=
\beta h_k+(1-\beta)u(x_k),
\tag{63}
\]

\[
x_{k+1}
=
x_k-\eta h_{k+1}.
\tag{64}
\]

选择

\[
\beta
=
\left(
\frac{\sqrt L-\sqrt\mu}
{\sqrt L+\sqrt\mu}
\right)^2,
\tag{65}
\]

\[
\eta
=
\frac{1}{\sqrt{\mu L}}.
\tag{66}
\]

则状态空间迭代的最坏情形模态渐近因子为

\[
q_{\mathrm{SSM}}
=
\frac{\sqrt L-\sqrt\mu}
{\sqrt L+\sqrt\mu}
=
\frac{\sqrt\kappa-1}{\sqrt\kappa+1},
\tag{67}
\]

且对每个 \(\kappa>1\),

\[
\boxed{
q_{\mathrm{SSM}}<q_{\mathrm{GD}}.
}
\tag{68}
\]

两种方法每次迭代都使用一次 \(u\) 的求值。

#### 证明

由于

\[
x_k-x_{k-1}=-\eta h_k,
\]

从 (63)-(64) 中消去 \(h_k\) 给出

\[
x_{k+1}
=
x_k
-
\eta(1-\beta)u(x_k)
+
\beta(x_k-x_{k-1}).
\tag{69}
\]

这是有效梯度步长为

\[
\alpha=\eta(1-\beta).
\]

的重球(recurrence)递推。

令

\[
r
=
\frac{\sqrt L-\sqrt\mu}
{\sqrt L+\sqrt\mu}.
\]

则 \(\beta=r^2\),且 (66) 给出

\[
\alpha
=
\eta(1-\beta)
=
\frac{4}{(\sqrt L+\sqrt\mu)^2}.
\]

对一个特征模态 \(\lambda\in[\mu,L]\),特征多项式为

\[
z^2-(1+\beta-\alpha\lambda)z+\beta.
\tag{70}
\]

在 \(\lambda=\mu\) 处它等于

\[
(z-r)^2,
\]

在 \(\lambda=L\) 处它等于

\[
(z+r)^2.
\]

对中间特征值,根构成模为 \(r\) 的复共轭对。因此最坏模态谱半径为 \(r\),证明 (67)。直接比较 (62) 和 (67) 给出 (68)。
\(\square\)

在端点模态处,重根可能产生多项式前置因子 \(kr^k\)。因此 (67) 是一个渐近谱因子。对每个 \(\epsilon>0\),它给出一个因子为 \(r+\epsilon\) 的几何界及相应的有限常数。

### 7.1 定理 5 的含义与局限

定理 5 证明 DC 归一化 ZOH 族在 SPD 二次类上包含一个严格单次查询加速器。它没有确立:

- 加速对每个非线性收缩都成立;
- 每个选择器调度都比基线快;
- 自适应选择器比最佳固定选择器更好;或
- 恢复重球本身是新颖的优化结果。

其作用是表明平衡归一化并未消除加速能力。

### 7.2 选择器集合上的鲁棒速率综合

更强的研究目标是

\[
\begin{aligned}
\underset{
\Lambda,B,C,\eta,P,\gamma
}{\operatorname{minimize}}
\quad&
\gamma
\\
\text{subject to}\quad&
\text{DC 归一化},
\\
&
P\succ0,
\\
&
\mathcal L(v;P,\gamma)\preceq0,
\qquad
\forall v\in\operatorname{vert}(\mathcal A).
\end{aligned}
\tag{71}
\]

若一个可行设计满足

\[
\gamma_{\mathrm{cert}}
<
q_{\mathrm{base}},
\tag{72}
\]

则认证集合中的每个选择器序列都有比所选基线严格更优的渐近 Lyapunov 因子。

问题 (71) 是鲁棒/共同 Lyapunov 综合,而非普通凸 SDP。证书因定理 4 而是有限的,但联合综合仍然非凸。

两个问题必须分开报告:

1. **选择器安全性:** 所有容许选择器序列是否稳定?
2. **选择器价值:** 学习或自适应选择是否改进最佳固定时间尺度?

共同最坏情形证书回答第一个问题。第二个需要在一个受限算子类上的单独定理或受控的经验比较。

在非平凡选择器区间上实现 (72) 之前,保守的论文标题是

> 经认证的保平衡时间尺度选择性状态空间求解器。

当严格速率分离被证明并在所声称设定下得到认证时,"加速"一词才变得恰当。

---

## 8. 鲁棒性与后验停机

共同证书还为完整学习求解器给出标准但有用的推论。

### 定理 6:加性状态扰动的输入-状态稳定性

假设定理 3 成立,并考虑受扰迭代

\[
\widetilde s_{k+1}
=
\mathcal T_{\Delta_k}(\widetilde s_k)+d_k,
\tag{73}
\]

其中理想转移满足

\[
\|\mathcal T_\Delta(s)\|_P
\leq
\rho\|s\|_P
\]

对每个容许 \(\Delta\) 成立。则

\[
\boxed{
\|\widetilde s_K\|_P
\leq
\rho^K\|\widetilde s_0\|_P
+
\sum_{j=0}^{K-1}
\rho^{K-1-j}\|d_j\|_P.
}
\tag{74}
\]

特别地,若

\[
\|d_k\|_P\leq\varepsilon,
\]

则

\[
\limsup_{K\to\infty}
\|\widetilde s_K\|_P
\leq
\frac{\varepsilon}{1-\rho}.
\tag{75}
\]

#### 证明

三角不等式给出

\[
\|\widetilde s_{k+1}\|_P
\leq
\rho\|\widetilde s_k\|_P+\|d_k\|_P.
\]

展开此标量递推即得结论。
\(\square\)

扰动通道必须显式陈述。新息误差、量化误差、观测扰动和直接状态噪声通常通过不同矩阵进入,因此有不同的诱导 \(P\)-范数增益。

### 定理 7:全状态残差停机证书

假设所选理想转移对唯一认证平衡 \(z^\star=(0,x^\star)\) 满足

\[
\|T_y(z)-z^\star\|_P
\leq
\rho\|z-z^\star\|_P,
\qquad
0\leq\rho<1,
\tag{76}
\]

则

\[
\boxed{
\|z-z^\star\|_P
\leq
\frac{\|z-T_y(z)\|_P}{1-\rho}.
}
\tag{77}
\]

#### 证明

\[
\begin{aligned}
\|z-z^\star\|_P
&\leq
\|z-T_y(z)\|_P
+
\|T_y(z)-z^\star\|_P
\\
&\leq
\|z-T_y(z)\|_P
+
\rho\|z-z^\star\|_P.
\end{aligned}
\]

整理即证 (77)。
\(\square\)

停机残差必须同时包含

\[
h_{k+1}-h_k
\]

和

\[
x_{k+1}-x_k.
\]

仅看 \(p_k\)、图像更新或 PSNR 变化,并不能认证持久记忆已平衡。

将 (77) 与图像投影

\[
\|\pi_x\|_P
:=
\sup_{z\neq0}
\frac{\|\pi_xz\|}{\|z\|_P}
\]

结合给出

\[
\|x-x^\star\|
\leq
\frac{\|\pi_x\|_P}{1-\rho}
\|z-T_y(z)\|_P.
\tag{78}
\]

连同 (2),

\[
\|x-x^\dagger(y)\|
\leq
\frac{\|\pi_x\|_P}{1-\rho}
\|z-T_y(z)\|_P
+
\|x^\star-x^\dagger(y)\|.
\tag{79}
\]

方程 (79) 清晰地把经认证的优化误差与不可避免的依赖任务的平衡偏差分离开来。

---

## 9. 理论蕴含的架构

各定理施加了具体的设计义务。

### 9.1 复原算子

使用平衡点具有指定含义的映射 \(G_{\theta,y}\) 或新息 \(u_{\theta,y}\)。对全局证书,新息必须满足全局收缩、强单调性/Lipschitz 或其他有效 IQC。对局部证书,必须构造相应的不变区域。

### 9.2 稳定生成器

使用

\[
\Lambda
=
\operatorname{diag}
\bigl(
\lambda_{\min}
+
\operatorname{softplus}(\ell_i)
\bigr),
\qquad
\lambda_{\min}>0.
\]

这使每个连续时间记忆极点严格稳定。

### 9.3 严格正有界选择器

参数化

\[
\delta_i
=
\delta_{i,\min}
+
(\delta_{i,\max}-\delta_{i,\min})
\operatorname{sigmoid}(g_i).
\]

严格下界防止冻结记忆平衡。有限上界定义紧致认证集。

### 9.4 精确输入绑定

不要独立学习 \(A_\Delta\) 和 \(B_\Delta\)。使用

\[
A_\Delta=e^{-\Delta\Lambda},
\qquad
B_\Delta=(I-A_\Delta)\Lambda^{-1}B.
\]

正是此参数绑定使稳态记忆增益与所选时间尺度无关。

### 9.5 推导的直通项

不要独立学习 \(D\)。令

\[
D=I-C\Lambda^{-1}B
\]

或对所选单射稳态预条件子 \(K_0\),令

\[
D=K_0-C\Lambda^{-1}B.
\]

### 9.6 可认证的选择器维度

数千通道的独立选择产生不可处理的顶点集。使用少量绑定的时间尺度组、标量选择器或结构化可分离证书。

### 9.7 完整状态停机

使用

\[
\left\|
\begin{bmatrix}
h_{k+1}-h_k\\
x_{k+1}-x_k
\end{bmatrix}
\right\|_P,
\]

而非仅图像方向的幅值,来终止。

---

## 10. 理论驱动的验证

实验应分别检验每一理论层次。

### 10.1 稳态透明性

对许多容许时间尺度,数值验证

\[
(I-A_\Delta)^{-1}B_\Delta
\approx
\Lambda^{-1}B
\]

和

\[
D+C(I-A_\Delta)^{-1}B_\Delta
\approx
I.
\]

将精确 ZOH 绑定与独立学习的 \(A_\Delta,B_\Delta\) 比较。

### 10.2 保平衡性

从多个记忆状态和图像初始化出发,验证:

1. 完整残差收敛到零;
2. 极限记忆收敛到零;以及
3. 不同选择器策略趋近同一学习图像平衡点。

### 10.3 完整环路证书

报告:

- 认证的 \(\rho\);
- 选择器区间或极点盒;
- Lyapunov 条件数;
- 已验证顶点的数量与结构;以及
- 证书是全局的还是局限于不变区域。

采样的雅可比范数可以伴随此结果,但不能取代统一证书。

### 10.4 速率分离

在相等单次新息查询预算下,比较:

1. 无记忆基线;
2. 固定时间尺度归一化 ZOH 记忆;
3. 自适应时间尺度归一化 ZOH 记忆;
4. 重置记忆消融;
5. 无约束循环记忆;以及
6. 标准不动点加速基线。

同时报告经验图像误差和全状态残差。较低的有限深度损失本身并不证明更好的渐近速率。

### 10.5 必要的消融

以下消融隔离所声称的结构:

- 移除 DC 归一化;
- 令 \(\delta_{\min}=0\);
- 独立于 \(A_\Delta\) 学习 \(B_\Delta\);
- 用固定极点替换时间尺度选择器;
- 仅稳定 \(A_\Delta\) 而无完整环路证书;
- 每步重置 \(h_k\);以及
- 用图像残差代替全状态残差停机。

---

## 11. 声称边界与相关工作定位

以下声称是背景事实,而非发表级新颖性:

- 循环隐藏状态可以总结优化历史;
- 共享循环求解器可被评估更多步;
- 状态空间滤波器包括动量和重球方法;
- 在所述条件下,精确 ZOH 保持连续线性系统的稳态响应;
- 共同 Lyapunov 函数认证任意切换;
- IQC 分析反馈互连;以及
- 不动点加速器可保持基础映射的不动点。

最接近的概念邻居包括:

1. 循环推理机和循环学习优化器;
2. 感知历史的算法展开;
3. 一阶优化的状态空间/IQC 分析;
4. 稳态多步方法;
5. 深度平衡模型和学习平衡求解器;
6. Anderson 和学习不动点加速;以及
7. 加速学习逆问题求解器。

### 11.1 用于定位的精选参考文献

以下主要参考文献应被视为强制比较点,而非可选背景:

- [循环推理机](https://arxiv.org/abs/1706.04008),用于为逆问题学习推理过程的持久循环状态;
- [用梯度下降学习如何用梯度下降学习](https://arxiv.org/abs/1606.04474),用于共享循环学习优化;
- [感知历史的算法展开](https://arxiv.org/abs/1912.07197),用于逆问题中显式的跨迭代历史;
- [通过积分二次约束分析与设计优化算法](https://arxiv.org/abs/1408.3595),用于一阶算法的状态空间/IQC 分析;
- [健忘一阶优化算法的迭代复杂度](https://arxiv.org/abs/1605.03529),用于稳态多步方法和模态复杂度;
- [深度平衡模型](https://arxiv.org/abs/1909.01377),用于权重绑定隐式平衡表示;
- [Anderson 加速速率分析](https://arxiv.org/abs/1810.08455),用于严格不动点加速结果;
- [神经不动点加速](https://arxiv.org/abs/2107.10254),用于学习不动点加速器;
- [神经深度平衡求解器](https://openreview.net/forum?id=B0oHOwT5ENL),用于独立于平衡映射学习求解器;
- [Anderson 加速的学习逆问题](https://arxiv.org/abs/2312.12693),用于最接近的逆问题加速设定;
- [Mamba](https://arxiv.org/abs/2312.00752),用于区分一般输入依赖选择性与本文研究的更窄时间尺度选择性;以及
- [控制系统中采样数据的稳态保持](https://doi.org/10.1109/CDC.2006.377528),用于采样下稳态增益保持的经典控制背景。

可辩护的候选贡献是组合构造

\[
\boxed{
\begin{array}{c}
\text{DC 归一化时间尺度选择性 ZOH 实现}
\\[2mm]
+
\text{连续选择器共同证书}
\\[2mm]
+
\text{有限顶点验证}
\\[2mm]
+
\text{证书约束的速率综合}.
\end{array}
}
\tag{80}
\]

(80) 中没有任何一行应在没有专门文献审计的情况下被呈现为独立地史无前例。

### 11.2 无效蕴含

\[
\rho(A_\Delta)<1
\Longrightarrow
\text{稳定完整求解器},
\]

\[
\sup_\Delta\rho(M_\Delta)<1
\Longrightarrow
\text{切换下的稳定性},
\]

\[
\text{常数 DC 增益}
\Longrightarrow
\text{动力学收敛},
\]

\[
\text{线性收敛}
\Longrightarrow
\text{加速},
\]

\[
\text{安全的任意选择}
\Longrightarrow
\text{自适应选择是有益的},
\]

\[
\text{收敛到学习平衡}
\Longrightarrow
\text{零复原偏差},
\]

以及

\[
\|p_k\|\approx0
\Longrightarrow
\|(h_k,x_k)-T_y(h_k,x_k)\|\approx0.
\]

---

## 12. 主文定理链

主文可围绕以下紧凑链条组织。

### 结果 A:稳态刻画

每个选定循环残差滤波器有稳态增益

\[
L_\xi=(I-A_\xi)^{-1}B_\xi,
\qquad
K_\xi=D_\xi+C_\xi L_\xi.
\]

其不动点满足

\[
h^\star=L_{\xi^\star}u(x^\star),
\qquad
K_{\xi^\star}u(x^\star)=0.
\]

### 结果 B:平衡透明 ZOH 构造

精确时间尺度选择,配合

\[
B_\Delta=(I-A_\Delta)\Lambda^{-1}B
\]

与

\[
D=I-C\Lambda^{-1}B
\]

给出

\[
\operatorname{Fix}(T_y)
=
\{0\}\times\operatorname{zer}(u_y)
\]

对每个容许选择器成立。

### 结果 C:统一切换非线性收敛

满足 (47) 的共同 \(P\)-度量和有效 IQC 乘子给出

\[
\|s_k\|_P\leq\rho^k\|s_0\|_P
\]

对任意容许依赖状态的时间尺度选择成立。

### 结果 D:有限连续集认证

对独立对角极点区间,连续 LMI 族等价于有限的顶点 LMI 集。

### 结果 E:速率分离

归一化 ZOH 族在 SPD 二次问题上包含最优调谐的重球递推,因此有严格优于最优定步长无记忆梯度法的渐近因子。更强的全选择器加速声称需要一个满足 \(\gamma_{\mathrm{cert}}<q_{\mathrm{base}}\) 的可行共同证书。

---

## 13. 未决技术任务

在本理论可被视为完整之前,以下各项必须被解决而非被假设:

1. 选择实际复原架构能够真正满足的新息类;
2. 确定证书是全局还是局部,并在局部情形下构造不变椭球;
3. 选择顶点验证在计算上现实的选择器分组;
4. 求解或近似求解鲁棒综合问题 (71);
5. 确定非平凡选择器区间是否容许 \(\gamma_{\mathrm{cert}}<q_{\mathrm{base}}\);
6. 区分"证明选择是安全的"定理与"自适应选择改进性能"的证据;
7. 指定 ISS 分析所用的精确扰动通道;以及
8. 完成对学习不动点加速、平衡求解器、无源性/IQC 约束学习动力学以及保平衡循环架构的聚焦文献审计。

这些才是真正的研究问题。SSM 可以存储优化历史这一宽泛观察,已不再是理论的中心。

---

## 14. 紧凑的面向发表的陈述

对固定观测,我们把复原算子与用于求解其平衡方程的循环机制分离开来。一般循环残差滤波器有一个依赖选择器的稳态增益

\[
K_\xi=D_\xi+C_\xi(I-A_\xi)^{-1}B_\xi,
\]

这恰好揭示了伪平衡点如何产生。我们构造一个带推导直通项的时间尺度选择性精确 ZOH 实现

\[
D=I-C\Lambda^{-1}B
\]

使每个容许时间尺度具有单位 DC 增益。因此,状态空间记忆是纯暂态修正,完整循环求解器与基础复原算子具有完全相同的图像平衡点。我们把完整非线性动力学表示为切换 Lur'e 系统,并给出一个共同 Lyapunov/IQC 条件,确保在任意依赖状态的时间尺度选择下线性收敛。对对角 ZOH 极点,连续选择器族容许一个有限顶点证书。最后,我们把安全收敛与加速分离开来:归一化族在 SPD 二次问题上严格改进无记忆速率,而一般非线性加速仅在认证速率击败所选基线时才被声称。
