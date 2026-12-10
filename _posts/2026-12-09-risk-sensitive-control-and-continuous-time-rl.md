---
title: "风险灵敏控制中的对数变换、二次 BSDE 与连续时间强化学习"
date: 2026-12-09 00:00:00 -0700
lang: zh-CN
permalink: /blog/risk-sensitive-control-and-continuous-time-rl/
categories: [blog]
excerpt: "从一个高斯终端成本出发，推导对数变换与二次 BSDE 的联系，比较部分观测和体制切换下的控制结果，再看 Jia 如何用价值过程的二次变差学习最优策略。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

假设两种方案的期望成本相同。第一种必定支付 <span markdown="0">\(T\)</span>，第二种支付 <span markdown="0">\(W_T^2\)</span>，其中 <span markdown="0">\(W\)</span> 是标准布朗运动。只看均值，两种方案无差别。若用参数 <span markdown="0">\(\theta>0\)</span> 的指数型风险准则评价成本，第一种仍值 <span markdown="0">\(T\)</span>，第二种的确定性等价成本则是

<div class="study-equation" markdown="0">
\[
\rho_\theta(W_T^2)=\frac1\theta\log\mathbb E e^{\theta W_T^2}
=-\frac{\log(1-2\theta T)}{2\theta},\qquad 2\theta T&lt;1 .
\]
</div>

这个值严格大于 <span markdown="0">\(T\)</span>，在 <span markdown="0">\(2\theta T\geq1\)</span> 时为无穷。尾部损失改变了方案排序，也限制了准则有意义的参数范围。下面讨论有限时域的指数型风险灵敏控制，文献更新至 2026 年 12 月 9 日。

## 同一个风险项如何出现在 HJB 和 BSDE 中

设扩散的漂移和波动系数为 <span markdown="0">\(b^a,\sigma^a\)</span>，运行成本为 <span markdown="0">\(c^a\)</span>，终端成本为 <span markdown="0">\(h\)</span>。先取有界成本和常数 <span markdown="0">\(\theta>0\)</span>。固定策略的剩余成本及其条件评价为

<div class="study-equation" markdown="0">
\[
C_{t,T}=\int_t^T c_s\,ds+h(X_T),\qquad
Y_t=\frac1\theta\log\mathbb E_t e^{\theta C_{t,T}} .
\]
</div>

**动态规划沿状态空间看。** 在 Markov 模型中，先对指数成本的期望取下确界，记乘法型值函数为 <span markdown="0">\(F\)</span>。令 <span markdown="0">\(v=\theta^{-1}\log F\)</span>。以 <span markdown="0">\(\mathcal L^a\)</span> 表示只含空间导数的扩散生成元。在经典解条件下，两种写法通过链式法则相连：

<div class="study-equation" markdown="0">
\[
\begin{aligned}
0 &amp;= F_t+\inf_a\{\mathcal L^aF+\theta c^a F\}, &amp; F(T,x)&amp;=e^{\theta h(x)},\\
0 &amp;= v_t+\inf_a\{\mathcal L^av+c^a+
                 \tfrac{\theta}{2}|(\sigma^a)^\top\nabla v|^2\},
   &amp; v(T,x)&amp;=h(x).
\end{aligned}
\]
</div>

乘法型方程在固定 Markov 策略下是线性的，优化仍需对动作取下确界。对数形式把风险代价写成沿噪声方向的梯度平方。价值对某个噪声方向越敏感，暴露于该方向的动作就越昂贵。有了模型与正则性，可以从 Hamiltonian 直接读出反馈；价值不光滑时，HJB 仍可在黏性解意义下研究，逐点求导和经典验证则需另给条件。[Dong 与 Shi，2026 年预印本 v2](https://arxiv.org/abs/2602.05361v2)

**倒向方程沿一条策略的轨迹看。** 在布朗滤过下，过程 <span markdown="0">\(\exp\{\theta(Y_t+\int_0^t c_s\,ds)\}\)</span> 是正鞅。作鞅表示并对它取对数，便得到倒向随机微分方程（BSDE）

<div class="study-equation" markdown="0">
\[
Y_t=h(X_T)+\int_t^T\left(c_s+\tfrac{\theta}{2}|Z_s|^2\right)ds
             -\int_t^T Z_s^\top dW_s .
\]
</div>

这里“二次增长”指生成元对鞅被积过程 <span markdown="0">\(Z\)</span> 的增长。在光滑 Markov 情形，固定策略值给出 <span markdown="0">\(Z=(\sigma^a)^\top\nabla v^a\)</span>。同一项在 HJB 里是梯度平方，在 BSDE 里是价值创新的瞬时方差率。对数变换解释了它的来源，BSDE 则可以在没有有限维光滑值函数时定义和比较条件价值。[Hu、Liang 与 Tang，SIAM 专著第 3 章](https://doi.org/10.1137/1.9781611979114.ch3)

## 两种方法各自能走多远

| 遇到的问题 | 对数变换与动态规划 | 二次增长 BSDE |
| --- | --- | --- |
| 已知有限维 Markov 模型，想求反馈 | 在状态空间同时比较各动作，低维模型可直接解 PDE，特殊结构有机会化为 Riccati 方程。 | 先沿给定策略评估价值。要证明最优性，还须优化生成元或建立相应的比较与验证定理。 |
| 随机系数、路径依赖、部分观测 | 条件对数期望仍有定义。若要写有限维 HJB，须找到足够的状态；滤波分布有时本身就是无限维的。 | 可以在观测滤过中工作，但必须找出该滤过的创新过程、鞅表示和跳补偿子。 |
| 成本无界或有跳 | 需检查指数矩；上面的高斯例子给出了精确阈值。体制跳还会把不同状态的值耦合起来。 | 有界终端常使 BMO 估计可用。无界终端、跳变量的指数增长和多维耦合分别需要额外条件，尤其是比较和唯一性。 |
| 对不同风险源赋予不同权重 | 一个常数参数的对数矩母函数给各布朗方向施加相同的风险系数。 | 可直接指定方向不同的二次生成元，并研究新准则的最小解、最大值原理及特殊模型的显式解。 |

第三行说明，换成 BSDE 并不会消除指数矩问题。BMO 估计控制从各停时往后的条件二次变差，在有界数据下常用于测度变换。Hu、Li 与 Wen 的 2026 年 11 月预印本 v3 处理无界终值、关于 <span markdown="0">\(Z\)</span> 凸且二次增长的生成元，允许控制进入扩散、控制域非凸。他们沿最优轨迹选取等价测度，建立二阶变分所需的条件估计。表中最后一行则已有具体模型，Hu、Ji、Xu 与 Xue 以二次 BSDE 的最小解构造非对称风险评价，并以配方法解出一类 LQ 问题。[Hu、Li 与 Wen，预印本 v3](https://arxiv.org/abs/2609.21451v3) · [Hu、Ji、Xu 与 Xue，ESAIM: COCV，2026](https://doi.org/10.1051/cocv/2026054)

## 马氏链、部分观测与近年的控制结果

有一个简单计算可以区分连续风险和切换风险。设一条可观测有限状态链的生成矩阵为 <span markdown="0">\(K=(k_{ij})\)</span>，乘法型方程的链项为 <span markdown="0">\(\sum_{j\ne i}k_{ij}(F_j-F_i)\)</span>。以 <span markdown="0">\(F_i=e^{\theta v_i}\)</span> 代入并除以 <span markdown="0">\(\theta F_i\)</span>，所得项为

<div class="study-equation" markdown="0">
\[
\sum_{j\ne i} k_{ij}\frac{e^{\theta(v_j-v_i)}-1}{\theta}.
\]
</div>

连续扩散贡献梯度平方，有限幅度的体制切换保留完整的指数差。在使用**补偿**计数鞅的 BSDE 记号下，线性跳幅已在生成元分解中单列，额外风险项相应为 <span markdown="0">\((e^{\theta u}-1-\theta u)/\theta\)</span>。这里 <span markdown="0">\(u\)</span> 是价值的跳幅。Hu、Liang 与 Tang 的专著第 5 章给出了带随机禀赋的切换市场投资问题，可与第 3 章的布朗模型对读。[Hu、Liang 与 Tang，第 5 章](https://doi.org/10.1137/1.9781611979114.ch5) · [Choutri 与 Djehiche，马氏链熵型 BSDE 与控制](https://doi.org/10.1016/j.bulsci.2019.01.004)

| 文献 | 模型与结论 |
| --- | --- |
| Sun、Kemajou-Brown 与 Menoukeu-Pamen（2018） | 对体制切换跳扩散建立风险灵敏最大值原理，联系伴随过程与值函数，并在基准投资问题中得到含切换 Riccati 方程的反馈。[ESAIM: COCV](https://doi.org/10.1051/cocv/2017039) |
| Sun 与 Menoukeu-Pamen（2018），Moon（2021） | 前者处理部分观测及相关噪声，后者引入均值场依赖。两者都从变分与伴随方程刻画最优控制；由必要条件推出充分性还要相应的凸性条件。[Stochastic Analysis and Applications](https://doi.org/10.1080/07362994.2018.1465824) · [IJRNC](https://doi.org/10.1002/rnc.5358) |
| Bo、Liao 与 Yu（2022） | 在信用投资中，只能观察存续股票价格和违约，驱动市场的可数状态链被隐藏。滤波分布成为 BSDE 生成元的无限维参数；截断、一致估计和验证给出解及最优策略。此处可观察的跳是违约事件。[Annals of Applied Probability](https://doi.org/10.1214/21-AAP1735) |
| Lin 与 Shi（2026） | 在含泊松跳、部分观测的正倒向控制系统中，允许非凸控制域和控制进入扩散等系数，以二次–指数递归方程建立全局最大值原理，给出最优控制的必要条件。同期勘误补充表述并纠正排印错误。[SPA 原文](https://doi.org/10.1016/j.spa.2026.104870) · [勘误](https://doi.org/10.1016/j.spa.2026.104958) |
| Buckdahn、Li、Li 与 Wang（2026） | 前向动力学与后向成本的系数可以依赖解的概率律，后向生成元还关于鞅被积过程二次增长。作者在这一均值场正倒向系统中建立全局随机最大值原理。[Annals of Applied Probability](https://doi.org/10.1214/25-AAP2230) |
| Dong 与 Shi（2026 年 9 月，预印本 v2） | 将指数型目标写成含二次生成元的递归控制，在黏性解框架中联系一、二阶伴随过程、广义 Hamiltonian 和价值函数的广义导数，允许非凸控制域。[arXiv v2](https://arxiv.org/abs/2602.05361v2) |

因此，把这一领域概括为“两种工具”会漏掉两类结果。求有限时域最优性的必要条件，尖峰变分与最大值原理承担了实质工作；求长期风险增长率，Biswas 与 Pradhan 在稳定性条件下解弱耦合非线性主特征值问题，并验证最优平稳 Markov 控制。若关心模型扰动，相对熵对偶还可以把某些投资问题写成投资者与对手之间的随机博弈。[Biswas 与 Pradhan](https://arxiv.org/abs/2207.07545) · [Lleo 与 Runggaldier，2026 年预印本](https://arxiv.org/abs/2606.20903)

## Jia 的 AMO 论文怎样把风险项变成学习信号

Yanwei Jia 采用**奖励最大化**约定。在连续扩散中，令总奖励等于终端奖励加上沿途的 <span markdown="0">\(r-\lambda\log\pi(a\mid t,x)\)</span>，再对这个总量取参数为 <span markdown="0">\(\epsilon\)</span> 的指数确定性等价。温度 <span markdown="0">\(\lambda>0\)</span> 激励动作探索，<span markdown="0">\(\epsilon<0\)</span> 表示对奖励风险的厌恶。熵奖励放在指数之内，所以随机探索也参与风险评价。[Jia，AMO 93，文章 58（2026），式 (7)](https://doi.org/10.1007/s00245-026-10412-4)

连续时间的小 <span markdown="0">\(q\)</span> 衡量短暂改用动作 <span markdown="0">\(a\)</span> 对价值的单位时间影响。取最优价值 <span markdown="0">\(J^*\)</span>，沿行为策略轨迹记 <span markdown="0">\(V_s=J^*(s,X_s)\)</span>。沿用上文仅含空间导数的 <span markdown="0">\(\mathcal L^a\)</span>，核心公式可以并列写成

<div class="study-equation" markdown="0">
\[
\begin{aligned}
q^*(t,x,a)&amp;=\partial_tJ^*+\mathcal L^a J^*+r+
        \tfrac{\epsilon}{2}|(\sigma^a)^\top\nabla J^*|^2,\\
M_s&amp;= V_s - V_t+\int_t^s (r_u-q^*(u,X_u,a_u))\,du
        +\tfrac{\epsilon}{2}([V]_s-[V]_t).
\end{aligned}
\]
</div>

定理 3 说明，真值使 <span markdown="0">\(M\)</span> 在任一可容许行为策略下成为鞅。反向识别还用到终值 <span markdown="0">\(J(T,x)=h(x)\)</span>、归一化 <span markdown="0">\(\int\exp(q(t,x,a)/\lambda)\,da=1\)</span>、光滑性以及候选价值二次变差的指数可积性。满足文中条件时，一个充分探索的策略从所有初值产生的鞅条件就能识别最优值与 <span markdown="0">\(q^*\)</span>，继而得到最优策略密度 <span markdown="0">\(\exp(q^*/\lambda)\)</span>。[Jia，式 (10)–(15) 与定理 3](https://link.springer.com/article/10.1007/s00245-026-10412-4)

为什么这对学习有用？连续路径上的 <span markdown="0">\([V]\)</span> 可以用相邻时刻**价值估计的增量平方和**逼近。这样就能用轨迹检验鞅增量的条件均值，而无需先估计波动矩阵或重复采样完整的指数回报。方程对 <span markdown="0">\(q\)</span> 是线性的，对 <span markdown="0">\(J\)</span> 仍是非线性的；直接套用风险中性策略梯度会漏掉二次变差随策略变化的贡献。实际执行随机策略还涉及采样时间。Jia 与 Zhou 的 JMLR 勘误澄清了连续独立抽样的可测性问题；Jia、Ouyang 与 Zhang 进一步分析了离散抽样并持有动作，在光滑扩散条件下给出加权已实现二次变差估计量的一阶弱偏差和有界方差。[Jia 与 Zhou，勘误](https://www.jmlr.org/papers/volume24/22-0755/erratum.pdf) · [Jia、Ouyang 与 Zhang，SICON，命题 5.5](https://doi.org/10.1137/25M1742199)

**刻画、收敛与实验有不同的适用范围。** Jia 的 Merton 投资模型给出了参数收敛，并对累计期望等价相对财富损失建立上界。在文中相应学习率与温度安排下，执行学到的确定性策略得到 <span markdown="0">\(O((\log N)^4)\)</span>，执行逐步降温的随机策略得到 <span markdown="0">\(\widetilde O(\sqrt N)\)</span>，其中 <span markdown="0">\(N\)</span> 是学习回合数。学习阶段都使用探索。LQ 部分则以模拟研究样本长度、风险参数和策略估计误差的关系。[Jia，定理 5–6 与第 5.2 节](https://link.springer.com/article/10.1007/s00245-026-10412-4)

## 延伸阅读时先辨认风险准则

- **总奖励的风险。** Xie 用优化确定性等价（OCE）处理更广的总奖励泛函，通过扩充状态恢复 Markov 表示，再构造鞅型 <span markdown="0">\(q\)</span>-learning。这里增加的状态记录了计算风险泛函所需的信息。[Xie，2025 年预印本](https://arxiv.org/abs/2512.02386)
- **跳扩散与体制切换下的动作探索。** Gao、Li 与 Zhou 将加性期望目标下的学习推广到跳扩散。Zhang 等以 Tsallis 熵研究切换系统的 <span markdown="0">\(q\)</span> 函数与鞅；Hu、Li、Li 与 Zeng 的 12 月 7 日修订预印本研究 Shannon 熵和不同动作域上的最优策略分布。这些工作的熵作用于策略，Jia 的风险参数则另作用于总奖励。[Mathematical Finance，2026](https://doi.org/10.1111/mafi.70027) · [Zhang 等，预印本 v2](https://arxiv.org/abs/2601.19299v2) · [Hu 等，预印本 v2](https://arxiv.org/abs/2611.38448v2)
- **弱正则性下的学习。** Asero 等的 2026 年 10 月预印本在动作不进入扩散、局部一致椭圆和受限漂移结构下，用 BSDE 的鞅被积过程定义 <span markdown="0">\(q\)</span>，把经典可微性要求降下来。它处理的是加性熵正则目标；若改用指数型总奖励，生成元的增长条件也随之改变。[Asero 等，预印本](https://arxiv.org/abs/2610.20169)
- **策略改进与学习误差。** Tang 与 Zhou 在受控扩散中证明，满足增长与正则条件时，精确探索策略改进具有指数收敛性。要得到数据驱动算法的误差和遗憾界，还需对函数逼近和随机逼近过程施加条件。这篇论文已正式发表于 JMLR。[Tang 与 Zhou，JMLR 27（2026）](https://www.jmlr.org/papers/v27/24-1928.html)
- **偏好随机化的投资者。** Dai、Dong、Jia 与 Zhou 把熵写进递归效用的聚合器。在 CRRA 不完全市场中，最优风险敞口服从高斯分布，其均值包含近视需求与跨期对冲需求。这里直接建模投资者对随机化的偏好。[Dai 等，2026 年预印本](https://arxiv.org/abs/2602.13544)

读这些论文时，可以先看两个地方：目标函数中，指数或熵究竟作用于哪个随机量；轨迹中，哪些噪声和跳跃能被决策者观测。前者决定方程里出现梯度平方、指数差还是单纯的探索奖励，后者决定这些量能否从样本中识别。
