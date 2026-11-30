---
title: "连续时间强化学习怎样解博弈？从闭环 Nash 到 Gibbs 条件响应"
date: 2026-11-30 00:00:00 +0000
lang: zh-CN
permalink: /blog/continuous-time-rl-games/
categories: [blog]
excerpt: "玩家临时改变动作后，对手接下来怎样行动？从这个问题出发，推导跳扩散博弈的离策略 Q 更新、冻结对手模型的 Gibbs 响应，以及两个高斯条件分布能够共存的条件。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

从一个可以心算的系统开始。两个人共同推动一个状态，<span markdown="0">\(\dot X=u_1+u_2\)</span>，初始位置是 1。玩家 2 当前的动作是 −1。玩家 1 想试试把自己的动作持续设成 0，一单位时间后状态在哪里？

如果玩家 2 执行反馈规则 <span markdown="0">\(u_2=-X\)</span>，轨迹是 <span markdown="0">\(X_t=e^{-t}\)</span>，终点约为 0.368。如果玩家 1 在预测中把对手当前的动作 −1 固定下来，轨迹就是 <span markdown="0">\(X_t=1-t\)</span>，终点是 0。两种预测使用完全相同的起点、初始动作和状态方程。若以终端位置 <span markdown="0">\(g(x)=x\)</span> 计收益，两次估值就相差约 0.368。强化学习用轨迹评价策略，首先要说清它在估计哪一种未来。

2026 年的两篇预印本恰好沿着这条分界线展开。Pengwei Wang、Na Li、Jiacheng Fan、Tielong Shen 和 Zuo Quan Xu 学习跳扩散博弈的闭环 Nash 反馈。Jisheng Liu 考察冻结对手当前动作后，各玩家学到的条件响应如何组成联合分布。后文关于 Liu 的数学结论按 v3 叙述。该文 v1、v2 由复旦大学数学科学学院的 Jisheng Liu 与 Jing Zhang 合署，v3 署名 Jisheng Liu。作者在 v2 已明确采用冻结响应模型。[Wang 等原文](https://arxiv.org/abs/2611.21272v1) · [Liu 与 Zhang，v1](https://arxiv.org/abs/2607.19928v1) · [v2](https://arxiv.org/abs/2607.19928v2) · [Liu，v3](https://arxiv.org/abs/2607.19928v3)

## 一、控制同时改变漂移、波动和跳幅

在 Wang 等的模型里，共有 <span markdown="0">\(N\)</span> 位玩家，状态 <span markdown="0">\(X_t\in\mathbb R^n\)</span>，玩家 <span markdown="0">\(j\)</span> 的动作为 <span markdown="0">\(u_{j,t}\)</span>。把动作合记为 <span markdown="0">\(u\)</span>，动力学与玩家 <span markdown="0">\(i\)</span> 的瞬时成本可写为

<div class="study-equation">
\[
\begin{aligned}
dX_t &= b(X_{t-},u_t)\,dt+\sigma(X_{t-},u_t)\,dW_t
       +\int_{\mathcal E}h(X_{t-},u_t,e)\,\widetilde N(dt,de),\\
b(x,u)&=Ax+\sum_j B_j u_j,\qquad
\sigma(x,u)=Cx+\sum_j D_j u_j,\\
h(x,u,e)&=E(e)x+\sum_j F_j(e)u_j,\\
c_i(x,u)&=x^\top N_i x+\sum_j u_j^\top R_{ij}u_j .
\end{aligned}
\]
</div>

<span markdown="0">\(W\)</span> 是布朗运动，<span markdown="0">\(\widetilde N\)</span> 是补偿 Poisson 随机测度，跳的强度测度为 <span markdown="0">\(\lambda(de)\)</span>。每人最小化自己的无限时域总成本 <span markdown="0">\(J_i(x;u)=\mathbb E_x\int_0^\infty c_i(X_t,u_t)\,dt\)</span>，权矩阵 <span markdown="0">\(N_i,R_{ij}\)</span> 均正定。给定一组增益 <span markdown="0">\(K=(K_1,\dots,K_N)\)</span>，记 <span markdown="0">\(Kx=(K_1x,\dots,K_Nx)\)</span>。闭环 Nash 要求对每个玩家和每个可容许的单边偏离，都有

<div class="study-equation">
\[
J_i(x;K^*)\ \leq\ J_i(x;u_i,K_{-i}^*).
\]
</div>

右边简记中，对手始终在**偏离后的轨迹**上取 <span markdown="0">\(u_{j,t}=K_j^*X_t\)</span>，在跳积分中取可预测的跳前值 <span markdown="0">\(K_j^*X_{t-}\)</span>。所以检验这个不等式时，玩家改变今天的动作，也改变对手明天实际施加的控制。[Wang 等，第 2 节和引理 2](https://arxiv.org/html/2611.21272v1#S2)

### 从价值矩阵推到一次策略更新

先固定一组使状态均方稳定的反馈 <span markdown="0">\(K\)</span>。每个玩家的价值都是二次型 <span markdown="0">\(V_i^K(x)=x^\top P_i x\)</span>。对任一当前动作 <span markdown="0">\(u\)</span>，用跳扩散的 Itô 公式计算生成元 <span markdown="0">\(\mathcal L^u\)</span>。式中省略了各系数的自变量。代入二次型后得到

<div class="study-equation">
\[
\mathcal L^u V_i^K(x)
=2x^\top P_i b+\sigma^\top P_i\sigma
  +\int_{\mathcal E} h^\top P_i h\,\lambda(de).
\]
</div>

最后一项可以手算。一次跳跃使价值变化 <span markdown="0">\(2x^\top P_i h+h^\top P_i h\)</span>。补偿项消去其中的一阶项，留下跳幅的平方。在当前策略下，<span markdown="0">\(c_i(x,Kx)+\mathcal L^{Kx}V_i^K(x)=0\)</span>。这给出了关于 <span markdown="0">\(P_i\)</span> 的线性 Lyapunov 方程，也可以通过当前策略的轨迹和积分 Bellman 恒等式估计 <span markdown="0">\(P_i\)</span>。[Wang 等，式（16）、（18）](https://arxiv.org/html/2611.21272v1#S3.SS1)

接着改策略。令 <span markdown="0">\(H_i=c_i+\mathcal L^u V_i^K\)</span>，对玩家自己的动作 <span markdown="0">\(u_i\)</span> 求导，将所有人的新动作同时设为 <span markdown="0">\(u_j=K_j^+x\)</span>。各行的一阶条件合在一起就是

<div class="study-equation">
\[
\begin{aligned}
\sum_j M_{ij}K_j^+&=-S_i,\\
G_{ij}&=D_i^\top P_iD_j
             +\int_{\mathcal E}F_i^\top P_iF_j\,\lambda(de),\\
M_{ii}&=R_{ii}+G_{ii},\qquad M_{ij}=G_{ij}\quad(j\ne i),\\
S_i&=B_i^\top P_i+D_i^\top P_iC
             +\int_{\mathcal E}F_i^\top P_iE\,\lambda(de).
\end{aligned}
\]
</div>

即使成本里没有 <span markdown="0">\(u_i^\top R u_j\)</span> 这样的乘积，共同噪声的平方也会产生交叉项。玩家 1 的一阶条件由 <span markdown="0">\(P_1\)</span> 加权，玩家 2 的由 <span markdown="0">\(P_2\)</span> 加权，因而一般有 <span markdown="0">\(M_{12}\ne M_{21}^\top\)</span>。各自的对角块正定只能保证固定对手后自己的最小化有唯一解。要让所有人同时完成这一步，还要验证整个块矩阵 <span markdown="0">\(M\)</span> 可逆。这就是多玩家策略迭代多出来的一关。[Wang 等，式（11）–（17）](https://arxiv.org/html/2611.21272v1#S3.SS1)

### 同一批数据怎样支持下一轮更新？

前面的算法 1 从轨迹估计 <span markdown="0">\(P_i\)</span>，组装 <span markdown="0">\(M,S\)</span> 仍用到模型。算法 2 改为直接从数据辨认这些块。固定目标反馈 <span markdown="0">\(K\)</span>，按原文约定定义

<div class="study-equation">
\[
Q_i^K(x,u)=V_i^K(x)+c_i(x,u)+\mathcal L^uV_i^K(x),
\qquad Q_i^K(x,Kx)=V_i^K(x).
\]
</div>

现在固定行为策略 <span markdown="0">\(\tilde u_{j,t}=K_j^0 X_t+e_{j,t}\)</span> 采样，其中 <span markdown="0">\(e_{j,t}\)</span> 是有界探测信号，未来要评价的 <span markdown="0">\(K\)</span> 可以与行为反馈不同。记 <span markdown="0">\(Q_{\rm beh}(s)=Q_i^K(X_s,\tilde u_s)\)</span>、<span markdown="0">\(Q_{\rm tar}(s)=Q_i^K(X_s,KX_s)\)</span>。两者在**同一条行为轨迹的同一个状态**上计算。因为生成元满足 <span markdown="0">\(\mathcal L^{\tilde u}V_i^K=Q_{\rm beh}-Q_{\rm tar}-c_i\)</span>，在观察窗口上积分并取条件期望 <span markdown="0">\(\mathbb E_t\)</span>，就得到

<div class="study-equation">
\[
\begin{aligned}
&V_i^K(X_t)-\mathbb E_t V_i^K(X_{t+h})
 +\mathbb E_t\int_t^{t+h}(Q_{\rm beh}(s)-Q_{\rm tar}(s))\,ds\\
&\hspace{30mm}=\mathbb E_t\int_t^{t+h}c_i(X_s,\tilde u_s)\,ds .
\end{aligned}
\]
</div>

端点的 <span markdown="0">\(V_i^K\)</span> 也可换成 <span markdown="0">\(Q_i^K(x,Kx)\)</span>。把状态和所有动作堆成向量 <span markdown="0">\(y\)</span>，写 <span markdown="0">\(Q_i^K=y^\top\mathbf Q_i^K y\)</span>，每个窗口便提供一行关于对称矩阵 <span markdown="0">\(\mathbf Q_i^K\)</span> 的**线性**方程。它对应于己方动作 <span markdown="0">\(u_i\)</span> 的块行直接给出 <span markdown="0">\(M_{ij}\)</span> 和 <span markdown="0">\(S_i\)</span>。下一轮只需重算目标动作和回归特征，原始轨迹可以复用，也用不着先辨识 <span markdown="0">\(A,B_j,D_j,F_j\)</span> 或跳跃强度。探测信号在这里负责让回归能够区分不同动作方向。[Wang 等，式（40）、（48）、（56）、（58）–（59）](https://arxiv.org/html/2611.21272v1#S3.SS2)

<section class="notice--info" aria-labelledby="game-contraction">
<h3 id="game-contraction">定理 1　局部收敛的充分条件</h3>
<p>令 \(\mathcal T\) 表示上述精确的同步策略更新。在以初始反馈 \(K^0\) 为中心、半径为 \(\delta\) 的闭球内，假设所有反馈均使系统均方稳定，块矩阵 \(M\) 处处可逆，且 \(\sup_K\|D\mathcal T(K)\|\leq\rho&lt;1\)。若初始更新量 \(\eta=\|\mathcal T(K^0)-K^0\|\leq(1-\rho)\delta\)，则每次迭代都留在球内。球内存在唯一不动点 \(K^*\)，它是闭环 Nash 均衡，且 \(\|K^\ell-K^*\|\leq\rho^\ell\eta/(1-\rho)\)。在同一初始化和定量持续激励下，使用精确总体条件矩的离策略回归逐轮给出相同的增益和值矩阵。</p>
</section>

**证明思路。** 由三角不等式，任一点更新后离球心至多 <span markdown="0">\(\rho\delta+\eta\leq\delta\)</span>。压缩映射原理给出唯一不动点，对相邻增益的差求几何级数即可得到误差界。还要把“不动点”认成“Nash”。在极限处固定其他玩家的规则，令 <span markdown="0">\(w_i=u_i-K_i^*X\)</span>。用 Itô 公式对成本配方，一阶交叉项由驻点条件消掉，偏离增加的成本恰为 <span markdown="0">\(\mathbb E\int_0^\infty w_i^\top M_{ii}w_i\,dt\geq 0\)</span>。对于离策略回归，持续激励确保总体方程的系数矩阵有一致的正最小奇异值，真二次型是其唯一解，因而两种更新逐轮相同。原文还给出在球心利用 Lyapunov 稳定裕度、奇异值和导数变化界验证这些假设的办法。[引理 2](https://arxiv.org/html/2611.21272v1#S2) · [定理 1、2](https://arxiv.org/html/2611.21272v1#S3.SS1) · [定理 3](https://arxiv.org/html/2611.21272v1#S3.SS2)

这种区分在数值例里很直观。两人二维算例从零反馈起步，它已经均方稳定，但按文中选取的范数有 <span markdown="0">\(\|D\mathcal T(0)\|_*\approx4.99\)</span>，初始点通不过收缩检验。两种采样算法实际分别经过 15、16 次更新停止。作者后来在各自第 3 次更新点附近验证了证书，因而从这些点启动的**精确迭代**有收敛保证。用一批有限样本学习时，条件期望需要估计。要界定这批样本的均衡误差或失稳概率，还需要额外的统计分析。[Wang 等，第 4 节](https://arxiv.org/html/2611.21272v1#S4)

## 二、知道每个人如何回应，能否让他们一起行动？

转到 Liu 的扩散模型。这里最大化收益。玩家 <span markdown="0">\(i\)</span> 观察到对手动作为 <span markdown="0">\(b=a_{-i}\)</span>，在评估余下时段时将 <span markdown="0">\(b\)</span> 固定，自己的动作和未来状态仍可随时间变化。记此单人问题的最优期望收益（含熵奖励）为 <span markdown="0">\(v_i(t,x;b)\)</span>，折现率为 <span markdown="0">\(\beta_i\)</span>，熵权重为 <span markdown="0">\(\gamma_i&gt;0\)</span>。设 <span markdown="0">\(f_i\)</span> 是即时收益，<span markdown="0">\(\mathcal L^{a_i,b}\)</span> 是给定动作下的扩散生成元，并记

<div class="study-equation">
\[
H_i(t,x,a_i,b)
=f_i(t,x,a_i)+\mathcal L^{a_i,b}v_i(t,x;b).
\]
</div>

固定 <span markdown="0">\((t,x,b)\)</span>，玩家选择己方动作的概率密度 <span markdown="0">\(p\)</span>，以最大化 <span markdown="0">\(\int(H_i-\gamma_i\log p)p\,da_i\)</span>。令 <span markdown="0">\(Z_i=\int\exp(H_i/\gamma_i)\,da_i\)</span> 有限，<span markdown="0">\(\pi_i=\exp(H_i/\gamma_i)/Z_i\)</span>。把 <span markdown="0">\(\log\pi_i=H_i/\gamma_i-\log Z_i\)</span> 代回去，目标就变为

<div class="study-equation">
\[
\int(H_i-\gamma_i\log p)p\,da_i
=\gamma_i\log Z_i-\gamma_i D_{\rm KL}(p\Vert\pi_i).
\]
</div>

KL 散度非负，取 <span markdown="0">\(p=\pi_i\)</span> 时为零。这一步同时给出了最优的 Gibbs 条件响应 <span markdown="0">\(\pi_i(a_i\mid a_{-i})\)</span> 和冻结 HJB 方程 <span markdown="0">\(\partial_t v_i-\beta_i v_i+\gamma_i\log Z_i=0\)</span>。对每位玩家重复求解，手上就有了 <span markdown="0">\(N\)</span> 个条件分布。若要在当前时空点共同抽取一次动作，还需一个联合密度，使它对每位玩家给出的条件概率都与上述结果相符。[Liu，式（10）–（14）](https://arxiv.org/html/2607.19928v3#S3.SS4)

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
A_1\mid A_2=a_2\sim\mathcal N(\alpha a_2,1),\qquad
A_2\mid A_1=a_1\sim\mathcal N(\kappa a_1,1).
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

论文自己的两人 LQ 例还出现了一个有意思的现象。漂移对两人的动作是线性可加的，但冻结对手会改变己方价值的空间梯度，所以依然出现交叉导数。作者给定的参数下，取 <span markdown="0">\(\gamma_1=\gamma_2=1\)</span> 时，相容性偏差约为 0.8049。将 <span markdown="0">\(\gamma_2/\gamma_1\)</span> 调到约 4.0745，两项混合偏导相等，所得二元高斯恰好恢复双方的条件响应。这个比值由该算例的参数决定。[Liu，第 8.2 节、表 1](https://arxiv.org/html/2607.19928v3#S8.SS2)

### 怎样从轨迹学到条件响应？

Liu 所用的小写 <span markdown="0">\(q\)</span> 是单位时间的动作评分。对冻结问题，最优评分和 HJB 方程给出

<div class="study-equation">
\[
q_i^*=(\partial_t-\beta_i)v_i+H_i,\qquad
\int e^{q_i^*/\gamma_i}\,da_i=1,\qquad
\pi_i(a_i\mid b)=e^{q_i^*/\gamma_i}.
\]
</div>

固定一次实验的 <span markdown="0">\(b\)</span>，让玩家 <span markdown="0">\(i\)</span> 按具有全支持的行为策略在时间网格取样，并在每个小区间内保持该动作。记 <span markdown="0">\(a_s\)</span> 为实际动作，<span markdown="0">\(f_{i,s}=f_i(s,X_s,a_s)\)</span>。在论文的正则性与可积条件下，对折现价值应用 Itô 公式可得到鞅

<div class="study-equation">
\[
e^{-\beta_i s}v_i(s,X_s;b)
+\int_t^s e^{-\beta_i r}
 \bigl[f_{i,r}-q_i^*(r,X_r,a_r,b)\bigr]\,dr .
\]
</div>

因此，正确的 <span markdown="0">\((v_i,q_i^*)\)</span> 应让每段经修正的价值增量条件均值为零。具体地，只要存在同一全支持行为策略，使该鞅条件对每个初值、每个冻结动作和每个时间网格都成立，再结合终值与指数归一化，就能识别最优解。不同轨迹可选不同 <span markdown="0">\(b\)</span>，同一条轨迹上用于评估的 <span markdown="0">\(b\)</span> 必须保持固定。换回 Wang 等的大写 <span markdown="0">\(Q\)</span>，其基线上有 <span markdown="0">\(Q_i^K(x,Kx)=V_i^K(x)\)</span>。这里的小写 <span markdown="0">\(q_i^*\)</span> 则通过指数归一化确定条件密度。这两种规范化决定了从观测数据中究竟要估计什么。[Liu，命题 26、定理 27](https://arxiv.org/html/2607.19928v3#S6.SS4) · [采样方法](https://arxiv.org/html/2607.19928v3#S7.SS2)

再回到开头的 <span markdown="0">\(u_2=-X\)</span>。要论证玩家 1 面对这个反馈规则时无法从偏离获益，需要比较偏离后整条状态轨迹上的成本，第一篇的配方恒等式正好给出这个结论。若数据记录的是“把 <span markdown="0">\(u_2\)</span> 固定在 −1 时，玩家 1 怎样应对”，它可以识别第二篇的条件响应。即使两边的条件响应恰能拼成联合分布，这批数据回答的仍是冻结实验中的问题。读一项博弈学习结果时，把**偏离后的对手行为、采样时的对手行为、定理刻画的解**逐一对上，才知道一条收敛曲线说明了什么。

## 延伸阅读

- **多人非零和博弈的策略迭代。** Vamvoudakis 与 Lewis（2011，*Automatica*）从确定性连续时间系统出发，用在线学习处理耦合的 Hamilton–Jacobi 方程。适合对照第一篇，观察引入受控噪声后哪些矩阵块是新增的。[Multi-player non-zero-sum games](https://doi.org/10.1016/j.automatica.2011.03.005)
- **有限玩家的另一种收敛机制。** Plank 与 Zhang（2026，预印本）研究各玩家只依赖自身状态、独立更新策略梯度的随机 LQ 博弈。成对相互作用对称时，势函数结构带来全局线性收敛。在非对称情形下，近似均衡的误差界取决于相互作用的不对称程度。[Learning Distributed Equilibria in Linear-Quadratic Stochastic Differential Games](https://arxiv.org/abs/2602.16555)
- **连续时间小写 q 的来源。** Jia 与 Zhou（2023，*JMLR*）在单人扩散控制中从短时偏离推导瞬时优势率，并用鞅联合刻画价值与 q 函数。可先读它，再看 Liu 怎样用冻结参数把单人学习嵌入多玩家问题。[q-Learning in Continuous Time](https://www.jmlr.org/papers/v24/22-0755.html)
- **平均场博弈中的一致性。** Guo、Xu 与 Zariphopoulou（2022，*Mathematics of Operations Research*）在有限时域平均场博弈中研究熵正则化。代表性玩家给定群体分布求最优反应，还要检验采用该反应产生的群体分布是否与最初假设一致。[Entropy Regularization for Mean Field Games with Learning](https://doi.org/10.1287/moor.2021.1238)
- **带机制转换与跳跃的零和博弈。** Hu、Jin、Li 与 Xu（2026，预印本）让双方策略同时依赖连续状态和离散机制，研究带熵正则的零和跳扩散博弈，并用投资问题展示算法。此处的解要求两方对同一目标分别最大化、最小化，形成鞍点。[Entropy Regularized Reinforcement Learning for Zero-Sum Stochastic Differential Games in a Regime-Switching Jump-Diffusion Process](https://arxiv.org/abs/2606.28669)
