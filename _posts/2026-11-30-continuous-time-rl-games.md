---
title: "连续时间强化学习怎样解博弈？从闭环 Nash 到 Gibbs 条件响应"
date: 2026-11-30 00:00:00 +0000
lang: zh-CN
permalink: /blog/continuous-time-rl-games/
categories: [blog]
excerpt: "玩家临时改变动作后，对手接下来怎样行动？从完整的状态方程和目标泛函出发，推导单人控制与多人 Nash 的学习更新，手算共同噪声怎样改变反馈，并检验各玩家的 Gibbs 响应能否共存。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

从一个可以心算的系统开始。两个人共同推动一个状态，<span markdown="0">\(\dot X=u_1+u_2\)</span>，初始位置是 1。玩家 2 当前的动作是 −1。玩家 1 想试试把自己的动作持续设成 0，一单位时间后状态在哪里？

如果玩家 2 执行反馈规则 <span markdown="0">\(u_2=-X\)</span>，轨迹是 <span markdown="0">\(X_t=e^{-t}\)</span>，终点约为 0.368。如果玩家 1 在预测中把对手当前的动作 −1 固定下来，轨迹就是 <span markdown="0">\(X_t=1-t\)</span>，终点是 0。两种预测使用完全相同的起点、初始动作和状态方程。若以终端位置 <span markdown="0">\(g(x)=x\)</span> 计收益，两次估值就相差约 0.368。强化学习用轨迹评价策略，首先要说清它在估计哪一种未来。

## 一、从一个人的最优控制到多个人的闭环 Nash 反馈

### 状态如何变化，每个人最小化什么？
{: #state-and-payoffs}

在 Wang 等的模型里，<span markdown="0">\(N\)</span> 位玩家共同影响状态 <span markdown="0">\(X_t\in\mathbb R^n\)</span>。玩家 <span markdown="0">\(j\)</span> 选择 <span markdown="0">\(m_j\)</span> 维控制 <span markdown="0">\(u_{j,t}\)</span>。给定初值 <span markdown="0">\(x\)</span>，状态方程为

<div class="study-equation">
\[
\begin{aligned}
dX_t &= \left(AX_t+\sum_{j=1}^N B_j u_{j,t}\right)dt\\
     &\quad+\left(CX_t+\sum_{j=1}^N D_j u_{j,t}\right)dW_t\\
     &\quad+\int_{\mathcal E}\left(E(e)X_{t-}+\sum_{j=1}^N F_j(e)u_{j,t}\right)
       \widetilde N(dt,de),\\
X_0 &= x .
\end{aligned}
\]
</div>

<span markdown="0">\(W\)</span> 是一维布朗运动。<span markdown="0">\(\widetilde N(dt,de)=N(dt,de)-\lambda(de)dt\)</span> 是补偿 Poisson 随机测度，<span markdown="0">\(e\)</span> 是跳跃标记。<span markdown="0">\(B_j,D_j,F_j(e)\)</span> 分别给出玩家 <span markdown="0">\(j\)</span> 的动作对漂移、扩散和跳幅的影响。状态反馈在跳积分中取可预测的跳前值。初始时刻取 0，每位玩家分别最小化自己的无限时域、无折现目标泛函

<div class="study-equation">
\[
J_i(x;u_1,\ldots,u_N)
 =\mathbb E_{x}\int_0^\infty
       \left[X_t^\top N_iX_t+
       \sum_{j=1}^{N}u_{j,t}^\top R_{ij}u_{j,t}\right]dt,
       \qquad i=1,\ldots,N .
\]
</div>

<span markdown="0">\(N_i\)</span> 衡量玩家 <span markdown="0">\(i\)</span> 在意的状态偏离，<span markdown="0">\(R_{ii}\)</span> 衡量自己的控制代价，<span markdown="0">\(R_{ij}\)</span> 衡量别人采取动作 <span markdown="0">\(u_j\)</span> 给自己带来的代价。原文假定这些权矩阵正定。以下将方括号内的瞬时成本记为 <span markdown="0">\(c_i(X_t,u_t)\)</span>。可容许的控制需满足相应的可测性、平方可积性与稳定要求。对于线性反馈 <span markdown="0">\(u_{j,t}=K_j X_t\)</span>，均方稳定指对所有初值有 <span markdown="0">\(\mathbb E_x\|X_t\|^2\to0\)</span>。[Wang 等，状态方程（1）与成本（2）](https://arxiv.org/html/2611.21272v1#S2)

给定对手的反馈规则 <span markdown="0">\(K_{-i}^*\)</span>，让玩家 <span markdown="0">\(i\)</span> 单独尝试可容许控制 <span markdown="0">\(v_i\)</span>。若偏离后的状态为 <span markdown="0">\(X^{v_i}\)</span>，对手的实际动作为 <span markdown="0">\(K_j^*X^{v_i}\)</span>。闭环 Nash 要求这组规则同时满足

<div class="study-equation">
\[
J_i(x;K^*)=\inf_{v_i}J_i(x;v_i,K_{-i}^*),
\qquad i=1,\ldots,N,\quad x\in\mathbb R^n .
\]
</div>

### 第一步，评价给定的反馈

先指定一组均方稳定的反馈 <span markdown="0">\(K\)</span>，计算每个人按这组规则行动的成本。线性闭环系统的状态是初值的随机线性变换，将它代回二次成本并取期望，得到 <span markdown="0">\(V_i^K(x)=x^\top P_i^Kx\)</span>。为写出关于 <span markdown="0">\(P_i^K\)</span> 的矩阵方程，记

<div class="study-equation">
\[
\begin{aligned}
A_K &= A+\sum_j B_jK_j,\\
C_K &= C+\sum_j D_jK_j,\\
E_K(e) &= E(e)+\sum_j F_j(e)K_j .
\end{aligned}
\]
</div>

对 <span markdown="0">\(X_t^\top P_i^K X_t\)</span> 用 Itô 公式。漂移贡献 <span markdown="0">\(A_K^\top P_i^K+P_i^K A_K\)</span>，布朗二次变差贡献 <span markdown="0">\(C_K^\top P_i^K C_K\)</span>。大小为 <span markdown="0">\(z\)</span> 的跳引起价值变化 <span markdown="0">\(2x^\top P_i^Kz+z^\top P_i^Kz\)</span>，补偿项消去线性项。把价值的平均变化率与瞬时成本相加并令其为零，即得到策略评价的 Lyapunov 方程

<div class="study-equation">
\[
\begin{aligned}
0 &= A_K^\top P_i^K+P_i^K A_K+C_K^\top P_i^K C_K\\
  &\quad+\int_{\mathcal E} E_K(e)^\top P_i^K E_K(e)\,\lambda(de)\\
  &\quad+N_i+\sum_j K_j^\top R_{ij}K_j .
\end{aligned}
\]
</div>

固定 <span markdown="0">\(K\)</span> 后，这个方程对未知矩阵 <span markdown="0">\(P_i^K\)</span> 是线性的。所有玩家共用相同的闭环系数，最后一行由各自的成本决定。用数据评价时，在任意窗口 <span markdown="0">\([t,t+\tau]\)</span> 上对同一个 Itô 等式取条件期望，便得到

<div class="study-equation">
\[
V_i^K(X_t)-\mathbb E_t V_i^K(X_{t+\tau})
=\mathbb E_t\int_t^{t+\tau}c_i(X_s,KX_s)\,ds .
\]
</div>

左端是起点和终点的状态二次型，右端是窗口累计成本。已知模型时解矩阵方程，在轨迹上则用这条积分等式估计同一个 <span markdown="0">\(P_i^K\)</span>。[Wang 等，第 3.1 节，算法 1](https://arxiv.org/html/2611.21272v1#S3.SS1)

### 第二步，先解单人情形的一次策略改进

只留一位控制者，略去其下标，写 <span markdown="0">\(B,D,F\)</span>、状态权 <span markdown="0">\(N_1\)</span>、控制权 <span markdown="0">\(R\)</span>。记 <span markdown="0">\(P=P^K\)</span> 为刚评价得到的矩阵。在给定状态 <span markdown="0">\(x\)</span> 短暂采取动作 <span markdown="0">\(u\)</span>，随后恢复原反馈。瞬时成本与未来价值变化率之和为 <span markdown="0">\(H(x,u;P)=c(x,u)+\mathcal L^u(x^\top P x)\)</span>，其中 <span markdown="0">\(\mathcal L^u\)</span> 为状态的生成元。把状态方程代入并按 <span markdown="0">\(u\)</span> 的次数展开，得到

<div class="study-equation">
\[
\begin{aligned}
H(x,u;P) &= x^\top T(P)x+2u^\top S(P)x+u^\top U(P)u,\\
T(P) &= N_1+A^\top P+PA+C^\top PC+\int E^\top PE\,d\lambda,\\
S(P) &= B^\top P+D^\top PC+\int F^\top PE\,d\lambda,\\
U(P) &= R+D^\top PD+\int F^\top PF\,d\lambda .
\end{aligned}
\]
</div>

这里所有关于 <span markdown="0">\(\lambda\)</span> 的积分均取遍标记空间 <span markdown="0">\(\mathcal E\)</span>，其中 <span markdown="0">\(E,F\)</span> 在相同的 <span markdown="0">\(e\)</span> 处取值。因为 <span markdown="0">\(U(P)\succ0\)</span>，对 <span markdown="0">\(u\)</span> 求导可求出唯一的改进反馈。代回原式，就能算出任意动作与新动作的成本差。

<div class="study-equation">
\[
\begin{aligned}
0 &= S(P)x+U(P)u^+,\qquad u^+=K^+x,\\
K^+ &= -U(P)^{-1}S(P),\\
H(x,u;P)-H(x,K^+x;P)
 &= (u-K^+x)^\top U(P)(u-K^+x).
\end{aligned}
\]
</div>

旧策略满足 <span markdown="0">\(H(x,Kx;P)=0\)</span>。在最后一式中取 <span markdown="0">\(u=Kx\)</span>，便有 <span markdown="0">\(H(x,K^+x;P)\le0\)</span>。由于状态成本正定，<span markdown="0">\(P\)</span> 给出了新闭环的严格 Lyapunov 不等式。沿新轨迹积分，得到 <span markdown="0">\(V^{K^+}(x)\le V^K(x)\)</span>。每一轮都在降低**同一个目标**。当更新前后的反馈相等时，最小化后的 Hamiltonian 对每个 <span markdown="0">\(x\)</span> 都为零，即 <span markdown="0">\(T(P)-S(P)^\top U(P)^{-1}S(P)=0\)</span>。这就是单人代数 Riccati 方程，取其稳定化解即可恢复最优反馈。

### 第三步，多人同时改策略时，每人对哪个变量求导？

回到 <span markdown="0">\(N\)</span> 位玩家。固定旧反馈的评价结果 <span markdown="0">\(P_i=P_i^K\)</span>，对 <span markdown="0">\(H_i=c_i+\mathcal L^u(x^\top P_i x)\)</span> 取玩家 <span markdown="0">\(i\)</span> 自己动作的偏导。成本项 <span markdown="0">\(u_j^\top R_{ij}u_j\)</span> 在 <span markdown="0">\(j\ne i\)</span> 时对此偏导为零。共同扩散和跳幅的平方则同时含有不同玩家的动作。展开得到

<div class="study-equation">
\[
\begin{aligned}
\tfrac12\nabla_{u_i}H_i
 &= R_{ii}u_i+B_i^\top P_i x\\
 &\quad+D_i^\top P_i\left(Cx+\sum_j D_j u_j\right)\\
 &\quad+\int_{\mathcal E}F_i(e)^\top P_i
    \left(E(e)x+\sum_j F_j(e)u_j\right)\lambda(de).
\end{aligned}
\]
</div>

让每个人都取新反馈 <span markdown="0">\(u_j=K_j^+x\)</span>。将上式中乘以 <span markdown="0">\(x\)</span>、<span markdown="0">\(u_i\)</span>、其他 <span markdown="0">\(u_j\)</span> 的系数分别收集，各玩家的一阶条件合成如下块线性方程

<div class="study-equation">
\[
\begin{aligned}
\sum_j M_{ij}K_j^+ &= -S_i,\\
G_{ij} &= D_i^\top P_iD_j+\int F_i^\top P_iF_j\,d\lambda,\\
M_{ii} &= R_{ii}+G_{ii},\\
M_{ij} &= G_{ij}\quad(j\ne i),\\
S_i &= B_i^\top P_i+D_i^\top P_iC+\int F_i^\top P_iE\,d\lambda .
\end{aligned}
\]
</div>

把各行堆叠起来，若 <span markdown="0">\(M\)</span> 可逆，联立解 <span markdown="0">\(MK^+=-S\)</span> 便完成了本轮改进。到不动点时，<span markdown="0">\(K^+=K\)</span>，同一组 <span markdown="0">\((P_1,\ldots,P_N,K)\)</span> 同时满足前面的 <span markdown="0">\(N\)</span> 个 Lyapunov 方程和这组驻点条件。这就是反馈 Nash 的耦合 Riccati 系统的一种写法。<span markdown="0">\(j\ne i\)</span> 时，<span markdown="0">\(R_{ij}\)</span> 在本人的动作偏导中消失，却仍通过策略评价影响 <span markdown="0">\(P_i\)</span>，因而会间接改变下一轮的反馈。[Wang 等，式（11）–（18）](https://arxiv.org/html/2611.21272v1#S3.SS1)

这里有两种耦合。第一种来自**状态的共同演化**。即使控制只进入漂移，本轮每人的 <span markdown="0">\(P_i\)</span> 也由整组旧反馈决定。第二种来自**共同噪声**。若两人的动作同时改变布朗扩散或跳幅，本轮求 <span markdown="0">\(K_i^+\)</span> 时就可能直接用到待求的 <span markdown="0">\(K_j^+\)</span>。第 <span markdown="0">\(i\)</span> 行由 <span markdown="0">\(P_i\)</span> 加权，通常 <span markdown="0">\(M_{12}\ne M_{21}^\top\)</span>。正定的对角块保证给定别人动作时自己的最小化有唯一解，整个联立系统的可逆性还须单独验证。

### 手算一次更新，同样的初值为什么得到不同策略？
{: #worked-example}

为单独比较两种更新，本文选取一个标量例子，令跳幅为零，保留两人共同控制的布朗噪声。为方便读数，以下写 <span markdown="0">\(u_i=-k_iX\)</span>，所以 <span markdown="0">\(k_i\)</span> 是前文反馈增益 <span markdown="0">\(K_i\)</span> 的相反数。状态与目标取为

<div class="study-equation">
\[
\begin{aligned}
dX_t &= (-X_t+u_{1,t}+u_{2,t})\,dt+(u_{1,t}+u_{2,t})\,dW_t,\\
J_i &= \mathbb E_x\int_0^\infty
       \left(X_t^2+u_{i,t}^2+\tfrac12u_{j,t}^2\right)dt,\qquad j\ne i .
\end{aligned}
\]
</div>

设 <span markdown="0">\(s=k_1+k_2\)</span>。对 <span markdown="0">\(X_t^2\)</span> 使用 Itô 公式，有 <span markdown="0">\(\frac{d}{dt}\mathbb E_x X_t^2=-[2(1+s)-s^2]\mathbb E_xX_t^2\)</span>。只要此方括号为正，积分即可得到 <span markdown="0">\(V_i(x)=p_i x^2\)</span>。再对自己的 Hamiltonian 求导，策略评价和改进分别是

<div class="study-equation">
\[
\begin{aligned}
p_i &= \frac{1+k_i^2+\tfrac12k_j^2}{2(1+s)-s^2},\\
(1+p_i)k_i^+ + p_i k_j^+ &= p_i .
\end{aligned}
\]
</div>

现在比较两种实验。**单人控制**把 <span markdown="0">\(u_2\)</span> 固定为零，玩家 1 得到 <span markdown="0">\(k^+=p/(1+p)\)</span>。**双人对称博弈**从相同反馈出发，由对称性 <span markdown="0">\(p_1=p_2=p\)</span>，两人共同更新得 <span markdown="0">\(k^+=p/(1+2p)\)</span>。从零反馈出发，两种实验第一次评价都给出 <span markdown="0">\(p=1/2\)</span>。单人只需求解 <span markdown="0">\((3/2)k^+=1/2\)</span>。双人则要联立

<div class="study-equation">
\[
\begin{pmatrix}3/2&1/2\\1/2&3/2\end{pmatrix}
\begin{pmatrix}k_1^+\\k_2^+\end{pmatrix}
=\begin{pmatrix}1/2\\1/2\end{pmatrix}.
\]
</div>

这给出单人 <span markdown="0">\(k^+=1/3\)</span>、双人各 <span markdown="0">\(k_i^+=1/4\)</span>。非对角的 <span markdown="0">\(1/2\)</span> 来自价值变化率中 <span markdown="0">\(p(u_1+u_2)^2\)</span> 的交叉项。把新策略带回评价式，得到下表。双人一行列出每位玩家的数值。

| 问题 | 第一次更新的增益 | 更新后价值系数 | 第二次更新的增益 | 稳定解的增益 |
|---|---:|---:|---:|---:|
| 单人，另一输入固定为零 | 1/3 | 10/23 | 10/33 | 0.302776 |
| 双人，从对称反馈出发 | 1/4 | 35/88 | 35/158 | 0.221946 |

最后一列也可以直接求。把 <span markdown="0">\(k^+=k\)</span> 代回评价与改进两式，单人增益满足 <span markdown="0">\(k^2+3k-1=0\)</span>，取正根 <span markdown="0">\((\sqrt{13}-3)/2\)</span>。双人对称增益满足 <span markdown="0">\(2k^3-5k^2-8k+2=0\)</span>，在 <span markdown="0">\((0,1/2)\)</span> 内的唯一根约为 0.221946，代回原式有 <span markdown="0">\(p\approx0.399105\)</span>。取这个稳定反馈并固定对手规则，对任何可容许的单边偏离 <span markdown="0">\(v_i\)</span>，将 <span markdown="0">\(pX_t^2\)</span> 的 Itô 等式与成本积分相加，所得成本增量等于 <span markdown="0">\((1+p)\mathbb E_x\int_0^\infty(v_{i,t}+kX_t)^2dt\ge0\)</span>。这一步验证它确为 Nash 均衡。

这个小例子还解释了为什么两套学习算法的收敛证明不同。双人第一次更新后的价值系数是 <span markdown="0">\(35/88\approx0.397727\)</span>，第二次更新后变成约 0.399141，成本出现了回升。两轮之间，对手也改变了反馈规则。单人问题中沿同一个目标成立的单调改进论证，在这里无法控制两人同步更新后的成本。下文的局部收缩证书正用于解决这一问题。

### 同一批数据怎样支持下一轮更新？

前面的算法 1 从轨迹估计 <span markdown="0">\(P_i\)</span>，组装 <span markdown="0">\(M,S\)</span> 仍用到模型。算法 2 改为直接从数据辨认这些块。固定目标反馈 <span markdown="0">\(K\)</span>，按原文约定定义

<div class="study-equation">
\[
\begin{aligned}
Q_i^K(x,u)  &= V_i^K(x)+c_i(x,u)+\mathcal L^uV_i^K(x),\\
Q_i^K(x,Kx) &= V_i^K(x).
\end{aligned}
\]
</div>

现在固定行为策略 <span markdown="0">\(\tilde u_{j,t}=K_j^0 X_t+e_{j,t}\)</span> 采样，其中 <span markdown="0">\(e_{j,t}\)</span> 是有界探测信号，未来要评价的 <span markdown="0">\(K\)</span> 可以与行为反馈不同。记 <span markdown="0">\(Q_{\rm beh}(s)=Q_i^K(X_s,\tilde u_s)\)</span>、<span markdown="0">\(Q_{\rm tar}(s)=Q_i^K(X_s,KX_s)\)</span>。两者在**同一条行为轨迹的同一个状态**上计算。因为生成元满足 <span markdown="0">\(\mathcal L^{\tilde u}V_i^K=Q_{\rm beh}-Q_{\rm tar}-c_i\)</span>，在观察窗口上积分并取条件期望 <span markdown="0">\(\mathbb E_t\)</span>，就得到

<div class="study-equation">
\[
\begin{aligned}
V_i^K(X_t)-\mathbb E_t V_i^K(X_{t+\tau})
 &= \mathbb E_t\int_t^{t+\tau}c_i(X_s,\tilde u_s)\,ds\\
 &\quad -\mathbb E_t\int_t^{t+\tau}
             \bigl[Q_{\rm beh}(s)-Q_{\rm tar}(s)\bigr]\,ds .
\end{aligned}
\]
</div>

### 从模型方程走到数据，单人和多人各做几次回归？
{: #learning-from-trajectories}

在第 <span markdown="0">\(\ell\)</span> 轮构造 <span markdown="0">\(y_K(x)=(x^\top,(K_1x)^\top,\ldots,(K_Nx)^\top)^\top\)</span>。设 <span markdown="0">\(\tilde y\)</span> 把其中的目标动作替换成实际记录的行为动作。上面等式中的每个二次型都可写作 <span markdown="0">\(y^\top\mathbf Q_i^K y=\langle yy^\top,\mathbf Q_i^K\rangle\)</span>，其中内积为矩阵元素逐项乘积之和。因此在同一批轨迹上，可以这样完成一轮学习。

1. **组装观测方程。** 对每个窗口，计算目标状态动作向量外积的“起点减终点”，加上窗口内“行为外积减目标外积”的积分，并按前式取条件期望。将这个对称矩阵的独立系数排成一行，组成特征矩阵 <span markdown="0">\(\Phi_K\)</span>。右端 <span markdown="0">\(r_i\)</span> 是玩家 <span markdown="0">\(i\)</span> 在这些窗口内实际累计成本的条件期望。实际计算时，条件期望须由样本估计。
2. **估计价值。** 对每个玩家求线性最小二乘 <span markdown="0">\(\Phi_K\theta_i=r_i\)</span>，由 <span markdown="0">\(\theta_i\)</span> 还原 <span markdown="0">\(\mathbf Q_i^K\)</span>（把非对角元合并时须计入交叉项的因子 2）。有一个玩家就有一个右端，有 <span markdown="0">\(N\)</span> 个玩家就有 <span markdown="0">\(N\)</span> 个右端，共用同一个特征矩阵。若 <span markdown="0">\(d=n+\sum_jm_j\)</span>，每个右端有 <span markdown="0">\(d(d+1)/2\)</span> 个待识别系数。窗口数量达到该数只满足行数要求，探测输入还须让各方向都得到激励。
3. **提取反馈。** 一个人从自己的动作块求 <span markdown="0">\(K^+=-Q_{uu}^{-1}Q_{ux}\)</span>。多个人从**各自**的 <span markdown="0">\(\mathbf Q_i^K\)</span> 取属于本人动作的一整行，拼出 <span markdown="0">\(M_{ij}=Q_{i,u_i u_j}\)</span> 和 <span markdown="0">\(S_i=Q_{i,u_i x}\)</span>，联立求解 <span markdown="0">\(MK^+=-S\)</span>。把 <span markdown="0">\(y_K(x)\)</span> 代回回归出的二次型，便恢复 <span markdown="0">\(x^\top P_i^Kx\)</span>。随后换上新目标反馈，再用原始轨迹进行下一轮回归。[Wang 等，式（50）、（51）、（56）与引理 10](https://arxiv.org/html/2611.21272v1#S3.SS2)

所以同一笔实验数据须记录联合动作，以及每个人的成本或据以计算成本的权重。若只保留某个加权总成本，再对所有动作一起最小化，得到的是指定权重下的规划者解。要检验 Nash，必须保留“谁在偏离、比较的是谁的成本”这两项信息。

<section class="notice--info" aria-labelledby="game-contraction">
<h3 id="game-contraction">定理 1　局部收敛的充分条件</h3>
<p>令 \(\mathcal T\) 表示上述精确的同步策略更新。在以初始反馈 \(K^0\) 为中心、半径为 \(\delta\) 的闭球内，假设所有反馈均使系统均方稳定，块矩阵 \(M\) 处处可逆，且 \(\sup_K\|D\mathcal T(K)\|\leq\rho&lt;1\)。若初始更新量 \(\eta=\|\mathcal T(K^0)-K^0\|\leq(1-\rho)\delta\)，则每次迭代都留在球内。球内存在唯一不动点 \(K^*\)，它是闭环 Nash 均衡，且 \(\|K^\ell-K^*\|\leq\rho^\ell\eta/(1-\rho)\)。在同一初始化和定量持续激励下，使用精确总体条件矩的离策略回归逐轮给出相同的增益和值矩阵。</p>
</section>

**证明思路。** 由三角不等式，任一点更新后离球心至多 <span markdown="0">\(\rho\delta+\eta\leq\delta\)</span>。压缩映射原理给出唯一不动点，对相邻增益的差求几何级数即可得到误差界。还要把“不动点”认成“Nash”。在极限处固定其他玩家的规则，令 <span markdown="0">\(w_i=u_i-K_i^*X\)</span>。用 Itô 公式对成本配方，一阶交叉项由驻点条件消掉，偏离增加的成本恰为 <span markdown="0">\(\mathbb E\int_0^\infty w_i^\top M_{ii}w_i\,dt\geq 0\)</span>。对于离策略回归，持续激励确保总体方程的系数矩阵有一致的正最小奇异值，真二次型是其唯一解，因而两种更新逐轮相同。原文还给出在球心利用 Lyapunov 稳定裕度、奇异值和导数变化界验证这些假设的办法。[引理 2](https://arxiv.org/html/2611.21272v1#S2) · [定理 1、2](https://arxiv.org/html/2611.21272v1#S3.SS1) · [定理 3](https://arxiv.org/html/2611.21272v1#S3.SS2)

这种区分在数值例里很直观。两人二维算例从零反馈起步，它已经均方稳定，但按文中选取的范数有 <span markdown="0">\(\|D\mathcal T(0)\|_*\approx4.99\)</span>，初始点通不过收缩检验。两种采样算法实际分别经过 15、16 次更新停止。作者后来在各自第 3 次更新点附近验证了证书，因而从这些点启动的**精确迭代**有收敛保证。用一批有限样本学习时，条件期望需要估计。要界定这批样本的均衡误差或失稳概率，还需要额外的统计分析。[Wang 等，第 4 节](https://arxiv.org/html/2611.21272v1#S4)

## 二、知道每个人如何回应，能否让他们一起行动？

Liu 先研究有限时域 <span markdown="0">\([t,T]\)</span>。所有玩家观察同一个 <span markdown="0">\(N\)</span> 维状态。玩家 <span markdown="0">\(i\)</span> 在时刻 <span markdown="0">\(t\)</span> 看到其余玩家的动作为 <span markdown="0">\(\bar a_{-i}\)</span>，在评估从现在到 <span markdown="0">\(T\)</span> 的收益时，假定对手一直保持这些动作。自己的动作仍可根据未来的时间与状态随机选择。

先看给定一组动作 <span markdown="0">\(a=(a_i,\bar a_{-i})\)</span> 时状态怎样演化，这里按玩家编号把各动作放回原位置。令 <span markdown="0">\(\mu_k(s,x,a)\)</span> 和 <span markdown="0">\(\nu_k(s,x,a)\)</span> 分别为第 <span markdown="0">\(k\)</span> 个状态分量的瞬时漂移和瞬时方差。一般模型允许它们依赖时间、全体状态和全体动作。各分量由独立布朗运动 <span markdown="0">\(W^k\)</span> 驱动。给定动作时的动力学及其对光滑函数 <span markdown="0">\(\varphi\)</span> 的空间生成元为

<div class="study-equation">
\[
\begin{aligned}
dX_s^k &= \mu_k(s,X_s,a)\,ds+\sqrt{\nu_k(s,X_s,a)}\,dW_s^k,\\
\mathcal L^{a_i,\bar a_{-i}}\varphi(t,x)
 &= \sum_{k=1}^N \mu_k(t,x,a)\,\partial_{x_k}\varphi(t,x)\\
 &\quad+\tfrac12\sum_{k=1}^N \nu_k(t,x,a)\,\partial^2_{x_kx_k}\varphi(t,x).
\end{aligned}
\]
</div>

现在让玩家 <span markdown="0">\(i\)</span> 使用随机策略。在状态 <span markdown="0">\(X_s\)</span>，其动作在 <span markdown="0">\(U\)</span> 上的密度记为 <span markdown="0">\(p_s(z)=p(z\mid s,X_s)\)</span>。探索状态从 <span markdown="0">\(X_t=x\)</span> 出发，用密度 <span markdown="0">\(p_s\)</span> 对上式中各分量的漂移与方差分别取平均。设 <span markdown="0">\(f_i\)</span> 为即时收益，<span markdown="0">\(g_i\)</span> 为终端收益，<span markdown="0">\(\beta_i\)</span> 为折现率，<span markdown="0">\(\gamma_i&gt;0\)</span> 为熵权重。玩家在可容许策略中最大化

<div class="study-equation">
\[
\begin{aligned}
J_i(t,x;p,\bar a_{-i})
 &= \mathbb E_{t,x}^{p,\bar a_{-i}}\!\left[
     \int_t^T e^{-\beta_i(s-t)}
      \int_U \bigl(f_i(s,X_s,z)-\gamma_i\log p_s(z)\bigr)p_s(z)\,dz\,ds\right.\\
 &\qquad\left.{}+e^{-\beta_i(T-t)}g_i(X_T)\right],\\
v_i(t,x;\bar a_{-i}) &= \sup_{p\in\Pi}J_i(t,x;p,\bar a_{-i}).
\end{aligned}
\]
</div>

内层积分同时计算当前策略的平均收益与熵奖励。期望还计入这份策略对未来状态、进而对终端收益的影响。冻结对手以后，这已经是一个完整的单人控制问题。[Liu，第 3.2、3.4 节](https://arxiv.org/html/2607.19928v3#S3.SS2)

要从光滑的价值函数读出当前应当怎样行动，可以把即时收益与未来价值的瞬时变化相加，得到 Hamiltonian

<div class="study-equation">
\[
H_i(t,x,a_i,\bar a_{-i})
=f_i(t,x,a_i)+\mathcal L^{a_i,\bar a_{-i}}v_i(t,x;\bar a_{-i}).
\]
</div>

固定 <span markdown="0">\((t,x,\bar a_{-i})\)</span>，动态规划要求选择当前动作密度 <span markdown="0">\(p\)</span> 来最大化 <span markdown="0">\(\int_U(H_i-\gamma_i\log p)p\,da_i\)</span>。令 <span markdown="0">\(Z_i=\int_U\exp(H_i/\gamma_i)\,da_i\)</span> 有限，<span markdown="0">\(\pi_i=\exp(H_i/\gamma_i)/Z_i\)</span>。把 <span markdown="0">\(\log\pi_i=H_i/\gamma_i-\log Z_i\)</span> 代回去，就有

<div class="study-equation">
\[
\int(H_i-\gamma_i\log p)p\,da_i
=\gamma_i\log Z_i-\gamma_i D_{\rm KL}(p\Vert\pi_i).
\]
</div>

KL 散度非负，取 <span markdown="0">\(p=\pi_i\)</span> 时为零。这给出最优的 Gibbs 条件响应，以及冻结 HJB 方程 <span markdown="0">\(\partial_t v_i-\beta_i v_i+\gamma_i\log Z_i=0\)</span>，终值为 <span markdown="0">\(v_i(T,x;\bar a_{-i})=g_i(x)\)</span>。让冻结值取遍可能的对手动作，对每位玩家就得到一整族条件密度 <span markdown="0">\(\pi_i(a_i\mid a_{-i})\)</span>。若要在当前时空点共同抽取一次动作，还需一个联合密度，使它对每位玩家给出的条件概率都与上述结果相符。[Liu，式（10）–（14）](https://arxiv.org/html/2607.19928v3#S3.SS4)

<section class="notice--info" aria-labelledby="game-compatibility">
<h3 id="game-compatibility">定理 2　Gibbs 条件响应的相容性</h3>
<p>固定 \((t,x)\)，为便于书写取每人一个标量动作。假设条件密度正且二次连续可微，乘积动作域的内部连通且单连通。存在以它们为全条件分布的联合密度，当且仅当下列混合偏导相等，且由相应梯度场积分得到的势函数 \(\Phi\) 满足 \(0&lt;\int e^\Phi da&lt;\infty\)。此时联合密度唯一，为 \(\psi=e^\Phi/\int e^\Phi da\)。</p>
<div class="study-equation">
\[
\partial_{a_j}\!\left(\frac{\partial_{a_i}H_i}{\gamma_i}\right)
=\partial_{a_i}\!\left(\frac{\partial_{a_j}H_j}{\gamma_j}\right),
\qquad i\ne j .
\]
</div>
</section>

**证明。** 若联合密度 <span markdown="0">\(\psi\)</span> 存在，则全条件密度等于 <span markdown="0">\(\psi\)</span> 除以只依赖 <span markdown="0">\(a_{-i}\)</span> 的边缘密度。对 <span markdown="0">\(a_i\)</span> 取对数导数，边缘项和 Gibbs 归一化项都消失，得到 <span markdown="0">\(\partial_{a_i}\log\psi=\partial_{a_i}\log\pi_i=\partial_{a_i}H_i/\gamma_i\)</span>。同一函数的混合偏导可交换，给出必要性。反过来，混合偏导相等意味着这些分量组成的向量场在上述域上是某个势 <span markdown="0">\(\Phi\)</span> 的梯度。将 <span markdown="0">\(e^\Phi\)</span> 归一化，逐个坐标求条件密度即可恢复 <span markdown="0">\(\pi_i\)</span>。注意对 <span markdown="0">\(a_j\)</span> 求导时，<span markdown="0">\(H_i\)</span> 中的延续价值 <span markdown="0">\(v_i(t,x;a_{-i})\)</span> 也随之变化，这会产生间接的交叉项。[Liu，定理 7、8 与命题 11](https://arxiv.org/html/2607.19928v3#S4.SS1)

### 手算两个高斯条件分布

用一个简化例子看清定理的两个条件。假设在某个状态，学到的两个响应如下，其中方差都取 1。

<div class="study-equation">
\[
\begin{aligned}
A_1\mid A_2=a_2 &\sim \mathcal N(\alpha a_2,1),\\
A_2\mid A_1=a_1 &\sim \mathcal N(\kappa a_1,1).
\end{aligned}
\]
</div>

两个方向的对数导数分别是 <span markdown="0">\(-a_1+\alpha a_2\)</span> 和 <span markdown="0">\(-a_2+\kappa a_1\)</span>。若 <span markdown="0">\(\alpha=1/2,\ \kappa=1/3\)</span>，交叉偏导不同，各自都合法的高斯响应无法同时成为一个联合分布的条件。若 <span markdown="0">\(\alpha=\kappa=r\)</span>，积分得到候选联合密度

<div class="study-equation">
\[
\psi(a_1,a_2)\ \propto\
\exp\!\left[-\tfrac12(a_1^2-2ra_1a_2+a_2^2)\right].
\]
</div>

当 <span markdown="0">\(|r|&lt;1\)</span> 时，二次型正定，上式归一化为二元高斯。当 <span markdown="0">\(r=1\)</span> 时，指数只依赖 <span markdown="0">\((a_1-a_2)^2\)</span>，沿对角线方向积不起来。这个边界例说明，在无界动作空间上，混合偏导相等以后仍须检查可积性。

### 论文的两人算例为什么会出现高斯响应？

论文第 8 节采用**一个共同的标量状态、无限时域和正折现率** <span markdown="0">\(\rho\)</span>。两人的动作均可取任意实数。玩家 <span markdown="0">\(i\)</span> 既希望状态靠近零，也希望少用控制，权重分别为 <span markdown="0">\(Q_i,R_i&gt;0\)</span>。给定两人的动作，状态满足第一式。把另一位玩家的动作冻结在 <span markdown="0">\(\bar a_j\)</span> 后，玩家 <span markdown="0">\(i\)</span> 的目标是第二式，这次没有终端收益。

<div class="study-equation">
\[
\begin{aligned}
dX_s &= (AX_s+B_1 a_{1,s}+B_2 a_{2,s})\,ds+\sqrt{\nu_0}\,dW_s,\\
v_i(x;\bar a_j)
 &= \sup_{p\in\Pi}\mathbb E_x^{p,\bar a_j}\!
      \int_0^\infty e^{-\rho s}\int_{\mathbb R}
      \bigl[-Q_iX_s^2-R_i z^2-\gamma_i\log p_s(z)\bigr]p_s(z)\,dz\,ds .
\end{aligned}
\]
</div>

此处 <span markdown="0">\(A&lt;0\)</span>，<span markdown="0">\(B_1,B_2\)</span> 以及单位时间的噪声方差 <span markdown="0">\(\nu_0\)</span> 都是常数。固定 <span markdown="0">\(x,\bar a_j\)</span>，Hamiltonian 中随己方动作 <span markdown="0">\(a_i\)</span> 改变的只有 <span markdown="0">\(-R_i a_i^2+B_i\partial_xv_i(x;\bar a_j)a_i\)</span>。将它除以熵权重、配方并取指数，就得到

<div class="study-equation">
\[
\pi_i(\cdot\mid x,\bar a_j)
=\mathcal N\!\left(\frac{B_i\,\partial_xv_i(x;\bar a_j)}{2R_i},
                   \frac{\gamma_i}{2R_i}\right).
\]
</div>

第二个参数是方差。为了求出均值中的价值梯度，把 <span markdown="0">\(v_i(x;\bar a_j)=-P_i x^2+\ell_i(\bar a_j)x+m_i(\bar a_j)\)</span> 代入折现 HJB。动作积分配方后留下 <span markdown="0">\((B_i\partial_xv_i)^2/(4R_i)\)</span>，再加一个依赖熵权重的常数。比较 <span markdown="0">\(x^2\)</span> 和 <span markdown="0">\(x\)</span> 的系数，得到

<div class="study-equation">
\[
\begin{aligned}
0 &= \frac{B_i^2}{R_i}P_i^2+(\rho-2A)P_i-Q_i,\\
\ell_i(\bar a_j) &= \frac{-2P_iB_j\bar a_j}{\rho-A+B_i^2P_i/R_i},\\
\partial_xv_i(x;\bar a_j) &= -2P_i x+\ell_i(\bar a_j).
\end{aligned}
\]
</div>

取第一式的正根，就能从给定状态和对手动作算出自己的高斯响应。即使漂移里没有两人的动作乘积，均值里仍含有对手动作，因而出现混合导数 <span markdown="0">\(B_i\ell_i'(\bar a_j)\)</span>。原文给定参数下，两人的熵权重均为 1 时，相容性偏差约为 0.8049。把 <span markdown="0">\(\gamma_2/\gamma_1\)</span> 调到约 4.0745，两项经过熵权重缩放的混合导数相等，此时二元高斯恰好实现双方的条件响应。[Liu，第 8 节，式（42）–（47）及表 1](https://arxiv.org/html/2607.19928v3#S8.SS1)

### 怎样从轨迹学到条件响应？

Liu 所用的小写 <span markdown="0">\(q\)</span> 是单位时间的动作评分。对冻结问题，最优评分和 HJB 方程给出

<div class="study-equation">
\[
\begin{aligned}
q_i^* &= (\partial_t-\beta_i)v_i+H_i,\\
\int e^{q_i^*/\gamma_i}\,da_i &= 1,\\
\pi_i(a_i\mid\bar a_{-i}) &= e^{q_i^*/\gamma_i}.
\end{aligned}
\]
</div>

回到有限时域问题。固定一次实验的对手动作 <span markdown="0">\(\bar a_{-i}\)</span>，让玩家 <span markdown="0">\(i\)</span> 按具有全支持的行为策略在时间网格取样，并在每个小区间内保持抽到的动作。此时观察的是这些实际动作驱动的状态轨迹。记 <span markdown="0">\(a_s\)</span> 为玩家 <span markdown="0">\(i\)</span> 的实际动作，<span markdown="0">\(f_{i,s}=f_i(s,X_s,a_s)\)</span>。在论文的正则性与可积条件下，对折现价值应用 Itô 公式可得到鞅

<div class="study-equation">
\[
e^{-\beta_i s}v_i(s,X_s;\bar a_{-i})
+\int_t^s e^{-\beta_i r}
 \bigl[f_{i,r}-q_i^*(r,X_r,a_r,\bar a_{-i})\bigr]\,dr .
\]
</div>

因此，正确的 <span markdown="0">\((v_i,q_i^*)\)</span> 应让每段经修正的价值增量条件均值为零。具体地，只要存在同一全支持行为策略，使该鞅条件对每个初值、每个冻结动作和每个时间网格都成立，再结合终值与指数归一化，就能识别最优解。不同轨迹可选不同的 <span markdown="0">\(\bar a_{-i}\)</span>，以观察条件响应怎样随对手动作改变。换回 Wang 等的大写 <span markdown="0">\(Q\)</span>，其基线上有 <span markdown="0">\(Q_i^K(x,Kx)=V_i^K(x)\)</span>，而这里的小写 <span markdown="0">\(q_i^*\)</span> 通过指数归一化确定动作的条件密度。[Liu，命题 26、定理 27](https://arxiv.org/html/2607.19928v3#S6.SS4) · [采样方法](https://arxiv.org/html/2607.19928v3#S7.SS2)

再回到开头的 <span markdown="0">\(u_2=-X\)</span>。面对这个反馈规则时，玩家 1 今天的动作会通过明天的状态改变对手明天的动作，检验闭环 Nash 必须计入这条影响。若实验把 <span markdown="0">\(u_2\)</span> 始终固定在 −1，玩家 1 学到的是给定这个数值的最优响应。改变冻结值，可以估计响应随对手动作变化的规律。即使对两位玩家都完成了这一步，仍须检验两族条件密度能否来自同一个联合分布。这个额外的一致性问题，正是由单人学习走到多人同时决策时出现的。

## 延伸阅读

- **多人非零和博弈的策略迭代。** Vamvoudakis 与 Lewis（2011，*Automatica*）从确定性连续时间系统出发，用在线学习处理耦合的 Hamilton–Jacobi 方程。适合对照第一篇，观察引入受控噪声后哪些矩阵块是新增的。[Multi-player non-zero-sum games](https://doi.org/10.1016/j.automatica.2011.03.005)
- **有限玩家的另一种收敛机制。** Plank 与 Zhang（2026，预印本）研究各玩家只依赖自身状态、独立更新策略梯度的随机 LQ 博弈。成对相互作用对称时，势函数结构带来全局线性收敛。在非对称情形下，近似均衡的误差界取决于相互作用的不对称程度。[Learning Distributed Equilibria in Linear-Quadratic Stochastic Differential Games](https://arxiv.org/abs/2602.16555)
- **连续时间小写 q 的来源。** Jia 与 Zhou（2023，*JMLR*）在单人扩散控制中从短时偏离推导瞬时优势率，并用鞅联合刻画价值与 q 函数。可先读它，再看 Liu 怎样用冻结参数把单人学习嵌入多玩家问题。[q-Learning in Continuous Time](https://www.jmlr.org/papers/v24/22-0755.html)
- **平均场博弈中的一致性。** Guo、Xu 与 Zariphopoulou（2022，*Mathematics of Operations Research*）在有限时域平均场博弈中研究熵正则化。代表性玩家给定群体分布求最优反应，还要检验采用该反应产生的群体分布是否与最初假设一致。[Entropy Regularization for Mean Field Games with Learning](https://doi.org/10.1287/moor.2021.1238)
- **带机制转换与跳跃的零和博弈。** Hu、Jin、Li 与 Xu（2026，预印本）让双方策略同时依赖连续状态和离散机制，研究带熵正则的零和跳扩散博弈，并用投资问题展示算法。此处的解要求两方对同一目标分别最大化、最小化，形成鞍点。[Entropy Regularized Reinforcement Learning for Zero-Sum Stochastic Differential Games in a Regime-Switching Jump-Diffusion Process](https://arxiv.org/abs/2606.28669)
