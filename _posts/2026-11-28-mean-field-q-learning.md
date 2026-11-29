---
title: "把一项群体策略只试行一分钟，能学到什么？｜平均场强化学习（三）"
date: 2026-11-28 00:00:00 +0000
lang: zh-CN
permalink: /blog/mean-field-q-learning/
categories: [blog]
excerpt: "从 Wei 与 Yu 的连续时间财富模型手算一次短期收益，再看群体规则和个体动作为什么需要两种 q 函数。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

一群投资者同时改变仓位，只试行一分钟，随后恢复原策略。这一分钟对终端平均财富有什么影响？对终端财富的方差呢？把这笔账算出来，就能理解 Xiaoli Wei 和 Xiang Yu 为什么要给「全体暂时换一种规则」定义连续时间的价值。

**平均场强化学习 · 第三篇**　[第一篇：讲义的 11 格分流](/blog/mean-field-reinforcement-learning/) · [第二篇：连续时间的条件分布](/blog/mean-field-continuous-time/)

## 从论文里的财富过程算起

Wei 与 Yu 第 6.1 节令 <span markdown="0">\(a_t\)</span> 表示投入风险资产的金额，<span markdown="0">\(b\)</span> 为超额收益率，<span markdown="0">\(\sigma\)</span> 为波动率。财富变化和不含熵项的终端收益部分为

<div class="study-equation">
\[
dX_t=a_t b\,dt+a_t\sigma\,dW_t,\qquad
G(\mu_T)=\mathbb E[X_T]-\lambda\,\mathrm{Var}(X_T).
\]
</div>

这里平均场的含义比「人群相互拥挤」更广。即使财富方程没有显式出现人群均值，规划者仍然在评价整个终端分布。只追踪一条财富路径，就看不到方差这一笔成本。论文还允许策略依赖时间、当前财富和财富分布，并在过程中加入探索的熵奖励。[Wei 与 Yu，第 6.1 节](https://arxiv.org/html/2306.16208v4#S6.SS1)

**手算最后一分钟。** 为了单独看清仓位的影响，暂取零熵权重，令最后一小段时间内每个人都持有固定金额 <span markdown="0">\(a\)</span>，并以零仓位为基准。这是对原模型的简化计算。布朗增量与期初财富独立，所以平均财富增加 <span markdown="0">\(ba\,\Delta t\)</span>，方差增加 <span markdown="0">\(\sigma^2a^2\,\Delta t\)</span>。试行仓位带来的单位时间净收益恰为

<div class="study-equation">
\[
\frac{\Delta G}{\Delta t}=ba-\lambda\sigma^2a^2.
\]
</div>

例如取 <span markdown="0">\(b=0.06,\ \sigma=0.2,\ \lambda=1\)</span>，投入 1 单位得到的单位时间净收益是 0.02，投入 2 单位则降为 −0.04。原因可以直接在方程里找到：仓位翻倍，期望收益翻倍，方差成本变为四倍。恢复论文中的随机策略、正熵权重和未来决策后，要估计的正是下面这个更一般的短时比较量。

## 从一天的 Q 到一分钟的 q
{: #continuous}

讲义第 5.5 节直接把 Xiaoli Wei、Xiang Yu 的工作列为连续时间的相关读物。连接两者的还有 Haotian Gu、Xin Guo、Xiaoli Wei、Renyuan Xu 的离散时间研究，其中的 *integrated Q-function* 同样评价分布和群体规则。把这几篇放在一起，一个自然的问题是：如果一次试行从一天缩短到一分钟，再缩短到趋近于零，哪一部分仍能告诉我们该不该换规则？[讲义第 5.5 节](https://arxiv.org/pdf/2607.01525v2#page=128) · [Gu 等，离散时间的群体 Q 函数](https://doi.org/10.1287/opre.2022.2395)

**先固定一条基准策略。** Wei 与 Yu（2025）采用熵正则化的收益最大化约定。记 <span markdown="0">\(J^\pi(t,\mu)\)</span> 为全体始终执行策略 <span markdown="0">\(\pi\)</span> 的期望收益。在时刻 <span markdown="0">\(t\)</span> 改为全体试行规则 <span markdown="0">\(h\)</span>，经过 <span markdown="0">\(\Delta t\)</span> 后恢复 <span markdown="0">\(\pi\)</span>，所得收益记为 <span markdown="0">\(Q_{\Delta t}^\pi(t,\mu,h)\)</span>。在论文的条件下，

<div class="study-equation">
\[
q^\pi(t,\mu,h)
=\lim_{\Delta t\downarrow0}
\frac{Q_{\Delta t}^\pi(t,\mu,h)-J^\pi(t,\mu)}{\Delta t}.
\]
</div>

若实验时长减半，换规则带来的收益差也会在一阶近似下减半。直接令时长趋零，每种测试规则都给出相同的基准价值。除以这段时间，留下的斜率才区分规则。若 <span markdown="0">\(h=\pi\)</span>，收益差自然为零；若 <span markdown="0">\(q^\pi(t,\mu,h)>0\)</span>，则从这个时间和分布出发，短暂试行 <span markdown="0">\(h\)</span> 有一阶收益。这是局部比较，后续策略已经固定。[Wei 与 Yu，定义 3.1](https://arxiv.org/html/2306.16208v4#S3) · [期刊版](https://doi.org/10.1007/s00245-024-10205-7)

这一步取斜率的思想来自 Yanwei Jia 和 Xun Yu Zhou 的单体连续时间 q-learning。平均场又多问了一层：若很多人同时换动作，未来价值会怎样随分布改变？在 Wei 与 Yu 的扩散模型里，价值写成 <span markdown="0">\(J^\pi(t,\mu)\)</span>。借用第一篇的图，把第 6 格的一小部分人向右挪，相当于沿某个方向扰动 <span markdown="0">\(\mu\)</span>；价值对这种扰动的敏感性由测度导数刻画。它进入动作打分所用的 Hamiltonian，把今天的动作与未来的群体价值接了起来。[Jia 与 Zhou 的单体模型](https://www.jmlr.org/papers/v24/22-0755.html) · [Wei 与 Yu，式 (3.14)](https://arxiv.org/html/2306.16208v4#S3)

**为什么同一篇论文需要两个 q？** 上式的 *integrated q* 给整套规则打分。真正改策略时，却要知道「处于当前财富水平的投资者，把某个仓位的概率提高一点值不值」。论文用 *essential q*，记为 <span markdown="0">\(q_e^\pi(t,x,\mu,a)\)</span>，给这个层次上的动作打分。它保留了群体分布 <span markdown="0">\(\mu\)</span>。用 <span markdown="0">\(\tau>0\)</span> 表示熵的权重，固定 <span markdown="0">\(t,\mu\)</span> 并将测试策略密度简写为 <span markdown="0">\(h(a\mid x)\)</span>，两种打分由下式连起来：

<div class="study-equation">
\[
q^\pi(t,\mu,h)=
\int \mu(dx)\int h(a\mid x)
\left[q_e^\pi(t,x,\mu,a)-\tau\log h(a\mid x)\right]da .
\]
</div>

先按每个状态的动作概率求平均，再按群体的状态分布求平均，并计入探索的熵奖励，就得到全体试行这套规则的分数。反过来改进策略时，同一 <span markdown="0">\(t,x,\mu\)</span> 下的动作密度与 <span markdown="0">\(\exp(q_e^\pi/\tau)\)</span> 成正比。算法不能直接观察那个瞬时斜率，作者因此让多种测试策略生成数据：正确的价值与群体 q 应使经奖励、折扣和 q 修正后的价值增量满足弱鞅条件。这个条件给出可用样本检验的平均关系，不要求每条轨迹的增量都等于零。[Wei 与 Yu，式 (3.13) 及第 4、5 节](https://arxiv.org/html/2306.16208v4#S3)

### 再改变两个条件，学习问题会怎样？

**模拟器只返回个体样本。** Wei、Yu 与 Fengyi Yuan 在连续时间跳扩散模型中，让代表性个体的动作 <span markdown="0">\(a\)</span> 与群体的测试规则 <span markdown="0">\(h\)</span> 分别进入一个解耦的 q 函数。模拟器没有直接给出整条人口分布时，算法利用抽样得到的个体状态估计它。想想第一篇的拥堵例子：固定车流测一辆车改道，与同时调整整批车的分流比例，需要能分别改变这两个输入。作者给出了共用的鞅评估条件；求 MFG 时让最优回应与群体策略一致，求 MFC 时按社会收益改进整套规则。[Wei、Yu 与 Yuan，第 3–5 节，2026 年修订版](https://arxiv.org/html/2407.04521v3)

**行动还能改变整个群体对共同冲击的暴露。** 第二篇的小艇模型中，共同噪声强度由环境指定。Zhenjie Ren、Xiaoli Wei、Xiang Yu 与 Xun Yu Zhou 的两篇 2026 年预印本进一步允许控制进入共同噪声系数。设想一群投资者都面对同一次市场波动，改变全体仓位也会改变群体财富分布对这次波动的反应。数学上，条件分布的随机波动给 HJB 方程带来一个关于整套策略的非线性项。于是前面逐个状态直接代入指数公式的做法，在一般情形下需要重新推导。[理论篇，第 3、4 节](https://arxiv.org/html/2604.27372v1)

理论篇在相应凹性等条件下用双层不动点刻画最优策略。给定旧策略，做一次改进本身就要解一个内层不动点。改进后不再变化，才满足外层的最优条件。算法篇用离散时刻实际抽取的动作产生数据，量化它们替代理想松弛模型数据时的误差，再用鞅正交条件估计价值和 q、用内层迭代更新策略。文中对内层迭代的收敛证明针对无限时域 LQ 情形。[Ren 等，算法篇](https://arxiv.org/abs/2604.27378) · [站内笔记：逐步抽样和松弛控制](/blog/mixed-policies-relaxed-controls/)

现在回看最后一分钟的试验：一张真实轨迹给出一次盈亏，多次试验才有机会估计规则对平均收益和风险的影响。讲义先确定该记录哪张人群分布、该试哪套规则；连续时间 q-learning 再利用短暂试行的价值变化来评估并改进规则。[重看第一篇的 11 格分流](/blog/mean-field-reinforcement-learning/)
