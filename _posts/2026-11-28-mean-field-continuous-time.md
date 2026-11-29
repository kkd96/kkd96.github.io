---
title: "一阵风吹过，为什么整群人都会移动？｜平均场强化学习（二）"
date: 2026-11-28 00:01:00 +0000
lang: zh-CN
permalink: /blog/mean-field-continuous-time/
categories: [blog]
excerpt: "从一个连续时间平均场控制方程出发，把群体中心和个体偏差分别求解。拖动共同噪声和反馈强度，看条件分布如何平移、收窄。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

上篇调度者每次下令，人群就移动一格。现在想象一队小艇在水面上持续调节速度，各艇有自己的扰动，全队又受同一阵风影响。一场风过后，整队偏离航道，艇与艇之间却可能仍很整齐。要把全队拉回中心，和要把散开的队形收紧，该调同一个参数吗？

**平均场强化学习 · 第二篇**　[第一篇：讲义的 11 格分流](/blog/mean-field-reinforcement-learning/) · [第三篇：Wei、Yu 的连续时间 q-learning](/blog/mean-field-q-learning/)

Carmona 与 Laurière 在讲义第 4、6 章用**离散时间**的线性二次（LQ）模型区分「偏差反馈」和「均值反馈」。这里另构造一个能手算的**连续时间**版本。下图的中心线是一条共同风况下全队的平均位置，阴影表示该风况下约 95% 个体的位置范围。先把共同噪声调为零，再把它调大，观察中心线和阴影宽度各怎样变。[讲义第 4、6 章](https://arxiv.org/html/2607.01525v2)

{% include mean-field-continuous.html %}

## 一条船的方程里，为什么会有整队的位置？

令 <span markdown="0">\(X_t\)</span> 为代表性小艇偏离航道的位置，<span markdown="0">\(u_t\)</span> 为控制速度。布朗运动 <span markdown="0">\(W_t\)</span> 表示这艘艇独有的扰动，独立的布朗运动 <span markdown="0">\(B_t\)</span> 表示全队共同经历的风。记 <span markdown="0">\(\mathcal F_t^B\)</span> 为截至时刻 <span markdown="0">\(t\)</span> 的共同风况信息。模型与反馈规则是

<div class="study-equation">
\[
\begin{aligned}
dX_t &= u_t\,dt+\sigma\,dW_t+\sigma_0\,dB_t,\\
\mu_t &= \mathcal L(X_t\mid\mathcal F_t^B),\qquad
m_t=\int x\,\mu_t(dx),\\
u_t &= -k(X_t-m_t)-\ell m_t .
\end{aligned}
\]
</div>

第一项反馈把小艇拉向当前队伍中心，第二项把整队拉回航道零点。譬如某艇在 3、中心在 2，它比队伍偏出 1，各艇都会收到共同的调节量 <span markdown="0">\(-2\ell\)</span>，这艘艇还要额外调节 <span markdown="0">\(-k\)</span>。给定风况后，所有艇的位置分布决定中心；反过来，中心又进入每艘艇的控制。这就是模型中的平均场反馈。对于一般的平均场扩散，漂移和波动都可以依赖完整的 <span markdown="0">\(\mu_t\)</span>。

## 分开求中心和队形

在状态方程两边对共同风况取条件期望。偏差 <span markdown="0">\(X_t-m_t\)</span> 的条件均值为零，个体噪声也平均掉了。然后把中心方程从个体方程中减去，记 <span markdown="0">\(Y_t=X_t-m_t\)</span>，得到两个可以分别求解的 Ornstein–Uhlenbeck 方程：

<div class="study-equation">
\[
\begin{aligned}
dm_t &= -\ell m_t\,dt+\sigma_0\,dB_t,\\
dY_t &= -kY_t\,dt+\sigma\,dW_t.
\end{aligned}
\]
</div>

从第一行立刻读出一个实验预测：把 <span markdown="0">\(k\)</span> 从 0.3 调到 2，只要保持同一条共同噪声路径，中心线就会原地不动。变的是第二行。设初始位置服从 <span markdown="0">\(\mathcal N(m_0,v_0)\)</span> 且独立于两种噪声。对 <span markdown="0">\(Y_t^2\)</span> 用 Itô 公式，条件方差满足 <span markdown="0">\(v'_t=-2k v_t+\sigma^2\)</span>。于是

<div class="study-equation">
\[
\begin{aligned}
m_t &= e^{-\ell t}m_0+\sigma_0\int_0^t e^{-\ell(t-s)}\,dB_s,\\
v_t &= e^{-2kt}v_0+\frac{\sigma^2}{2k}(1-e^{-2kt}),\\
\mu_t &= \mathcal N(m_t,v_t).
\end{aligned}
\]
</div>

这给了读图时可核对的数值。取 <span markdown="0">\(\sigma=0.6,\ k=1,\ v_0=0.25\)</span>，长期的队内方差是 <span markdown="0">\(0.36/2=0.18\)</span>，标准差约为 0.424。四个时间单位后，阴影的半宽已经接近 <span markdown="0">\(1.96\times0.424\approx0.83\)</span>。把共同噪声调大，整条带子会随风移动，同一时刻的宽度保持不变。若收集许多天、把不同风况下的位置全部混在一起，总方差还会多出一项 <span markdown="0">\(\mathrm{Var}(m_t)\)</span>。这正是「在同一群体内有多分散」与「不同群体的中心差多远」的区别。

图里每隔 <span markdown="0">\(\Delta t=0.05\)</span> 画一个点。中心用上式给出的精确高斯转移抽样，方差直接代入解析式；相邻点间用直线连接。改变滑块时重复使用同一组标准正态随机数（种子 2026），所以可以沿同一条共同冲击路径比较不同参数。

## 两个反馈强度可以由优化算出来吗？

可以。假设规划者同时在乎队形、航道和油耗，以折扣率 <span markdown="0">\(\rho>0\)</span> 最小化人均成本

<div class="study-equation">
\[
J(u)=\mathbb E\int_0^\infty e^{-\rho t}
\left[c_{\rm d}(X_t-m_t)^2+c_{\rm m}m_t^2+r u_t^2\right]dt .
\]
</div>

其中 <span markdown="0">\(c_{\rm d},c_{\rm m},r\)</span> 都为正。令 <span markdown="0">\(\bar u_t=\mathbb E[u_t\mid\mathcal F_t^B]\)</span>。总控制可以拆成调节队形的 <span markdown="0">\(u_t-\bar u_t\)</span> 和调节中心的 <span markdown="0">\(\bar u_t\)</span>；两者的交叉项取期望后为零。队内偏差只受前一项控制，中心只受后一项控制，于是原问题拆为两个标量 LQ 问题。

每个子问题的状态记作 <span markdown="0">\(z\)</span>，状态成本权重记作 <span markdown="0">\(c\)</span>。把二次价值 <span markdown="0">\(Pz^2+\text{常数}\)</span> 代入折扣 HJB 方程，对速度 <span markdown="0">\(u\)</span> 最小化，得到 <span markdown="0">\(u^*=-Pz/r\)</span>。令反馈强度 <span markdown="0">\(g=P/r\)</span>，二次项的系数满足

<div class="study-equation">
\[
g^2+\rho g=c/r,\qquad
g=\frac{\sqrt{\rho^2+4c/r}-\rho}{2}.
\]
</div>

取 <span markdown="0">\(\rho=0.5,\ r=1,\ c_{\rm d}=1.5,\ c_{\rm m}=0.5\)</span>，分别得到 <span markdown="0">\(k^*=1,\ \ell^*=0.5\)</span>，正好是图的默认反馈。把 <span markdown="0">\(k\)</span> 调高会让队形更紧，却要花更多油；这个目标下最划算的值已经把两笔成本算在一起。此例的噪声以加法进入，调节 <span markdown="0">\(\sigma_0\)</span> 会改变轨迹与预期成本，最优反馈系数仍由上面的二次方程给出。

## 哪一步才需要强化学习？

这个算例已知动力学和成本，直接解方程就得到最优反馈。讲义第 6 章关心另一种信息条件：若只能向模拟器提交反馈、看到一批轨迹与成本，怎样估计改变反馈参数带来的收益？理想模拟器能提供条件均值，有限群体模拟器要用同一共同冲击下的多名个体估计它。把不同风况的艇混在一起求均值，就会把用于控制的中心也平均掉。[讲义第 6.1.5 节](https://arxiv.org/pdf/2607.01525v2#page=141)

Wei 与 Yu 则在连续时间里问，如果全体只在一个很短的时间段改用另一项随机策略，再恢复原来的策略，价值会怎样变化？下一篇从他们的均值–方差投资模型手算这个变化率，并看允许控制进入共同噪声系数后，策略改进还会多出哪一步。[第三篇：把一项群体策略只试行一分钟，能学到什么？](/blog/mean-field-q-learning/)
