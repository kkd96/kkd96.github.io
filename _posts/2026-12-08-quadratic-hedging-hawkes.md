---
title: "跳跃成簇时，股票能对冲多少风险？从均方对冲到 Hawkes 市场"
date: 2026-12-08 00:00:00 -0700
lang: zh-CN
permalink: /blog/quadratic-hedging-hawkes/
categories: [blog]
excerpt: "从一笔方差互换出发，用投影解释均方对冲与均值–方差投资的关系，再读两项 Hawkes 研究：静态加入一只期权能减少多少误差，粗糙模型的近似股票头寸又能否达到最优精度。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

卖出一笔方差互换，意味着到期按已实现方差与事先约定的固定水平之差结算，差额再乘以合约名义金额。假如股票先涨后跌，收盘恰好回到起点，两段波动仍会计入互换支付。交易员可以沿途调整股票头寸，也可以在期初买入一只看涨期权。怎样判断这只期权值不值得加入对冲组合？要看它能抵消多少**股票对冲以后剩下的误差**。

在有跳跃的市场，这一点尤其直观。交易员可以根据刚发生的价格跳跃调整下一刻的持仓，却只能用跳跃发生前已经持有的头寸应对这一跳。Callegaro 等人计算了静态期权在这种市场中能补上多少风险。Wang 与 Wang 换了一个问题：如果市场会记住很久以前的跳跃，用较易计算的记忆核生成股票头寸，实际交易还能做到多好？[MOR 论文](https://doi.org/10.1287/moor.2024.0804) · [Wang 与 Wang 的预印本](https://arxiv.org/abs/2609.08541v1)

## 给定一笔负债，怎样定义最好的对冲？
{: #definition}

设 <span markdown="0">\(H\)</span> 是到期时需支付的随机金额，<span markdown="0">\(S\)</span> 是贴现后的可交易资产价格，<span markdown="0">\(x\)</span> 是初始现金。所有金额采用同一计价单位。在选定的概率测度下设 <span markdown="0">\(H\)</span> 平方可积。用可预测策略 <span markdown="0">\(\vartheta\)</span> 自融资交易，累计收益记作 <span markdown="0">\(G_T(\vartheta)=\int_0^T\vartheta_t\,dS_t\)</span>。给定初始现金的**全局均方对冲**问题是

<div class="study-equation">
\[
v_H(x)=\inf_{\vartheta\in\mathcal A}
\mathbb E\!\left[(H-x-G_T(\vartheta))^2\right].
\]
</div>

<span markdown="0">\(\mathcal A\)</span> 指市场允许的策略，这里取能产生平方可积收益的可容许策略。在下文的单只股票鞅模型中，具体要求 <span markdown="0">\(\mathbb E^Q\int_0^T\vartheta_t^2\,d\langle S\rangle_t<\infty\)</span>，从而累计收益是平方可积鞅。平方使少付和多付同样计入误差，也使一次大的偏差比几次小偏差受到更重的惩罚。在可达收益构成闭线性子空间时，最优收益就是 <span markdown="0">\(H-x\)</span> 在该空间上的正交投影。最小值为零意味着以资金 <span markdown="0">\(x\)</span> 可以几乎必然地复制到期支付。若初资也能选择，再对 <span markdown="0">\(x\)</span> 取最小值，得到资金和头寸都已最优时的残余风险。二次对冲还包括另一种经典准则，即逐时最小化未来追加成本的条件风险；下文均采用上面的终端准则。[Pham（2000），连续时间二次对冲综述](https://doi.org/10.1007/s001860050091)

两篇 Hawkes 对冲论文都在各自的风险中性测度 <span markdown="0">\(Q\)</span> 下工作，并保证贴现股票是平方可积鞅。假设初始信息平凡。令 <span markdown="0">\(M_t=\mathbb E^Q[H\mid\mathcal F_t]\)</span>，Galtchouk–Kunita–Watanabe（GKW）分解给出

<div class="study-equation">
\[
M_t=\mathbb E^Q[H]+\int_0^t\vartheta_s^*\,dS_s+L_t,
\qquad L_0=0,\quad \langle L,S\rangle=0.
\]
</div>

最后一项与股票交易收益正交。它不必与股价独立，却已经无法再靠调整股票头寸降低均方误差。最优初资是 <span markdown="0">\(\mathbb E^Q[H]\)</span>，最小误差是 <span markdown="0">\(\mathbb E^Q[L_T^2]\)</span>。若初资固定为 <span markdown="0">\(x\)</span>，还须加上 <span markdown="0">\((x-\mathbb E^Q[H])^2\)</span>。这里用到了股票收益在 <span markdown="0">\(Q\)</span> 下均值为零。换到带有风险溢价的历史测度，最优初资和策略要重新求解。[Černý 与 Kallsen（2007）](https://doi.org/10.1214/009117906000000872) · [Wang 与 Wang，第 1 节式 (3)](https://arxiv.org/pdf/2609.08541v1#page=3)

### 经典文献怎样处理漂移、随机波动率与跳跃？

- **股票带漂移。** Černý 与 Kallsen 在一般半鞅市场引入机会过程。它刻画从当前时刻起，利用未来交易能把一单位初始偏差的均方损失降低到什么程度。最优头寸既取决于负债本身，也会随当前对冲财富与负债价值的偏差调整。[Černý 与 Kallsen（2007），第 3、4 节](https://doi.org/10.1214/009117906000000872)
- **波动率本身也有风险。** Biagini、Guasoni 与 Pratelli 通过随机指数之间的方程刻画方差最优测度，分别给出波动率按扩散过程演化和波动率发生跳变的例子，并讨论何时可达收益空间具有投影所需的闭性。[Biagini、Guasoni 与 Pratelli（2000）](https://users.dm.unipi.it/pratelli/research/3pisani.pdf)
- **跳跃强度随机。** Lim 研究布朗运动和双随机泊松过程驱动的不完备市场，用倒向随机微分方程给出最优对冲策略的表示，并将它用于违约风险对冲。随机强度允许风险随环境变化；它如何受到同一计数过程既往事件的反馈，还需要写入模型。[Lim（2005）](https://doi.org/10.1137/040610933)
- **更一般的跳跃价格。** Kohlmann、Xiong 与 Ye 考察具有有界跳幅的拟左连续半鞅。在文中的条件下，一条倒向半鞅方程刻画方差最优鞅测度与原测度的等价性，另一条方程用于表示给定支付的最优策略与成本。[Kohlmann、Xiong 与 Ye（2010）](https://doi.org/10.1080/13504860903075605)

## 与均值–方差投资组合选择有什么关系？
{: #portfolio}

对冲者已经有一笔需要支付的 <span markdown="0">\(H\)</span>。均值–方差投资者则从既定资本出发，为自己的终端财富 <span markdown="0">\(X_T\)</span> 选取一个可达的期望目标 <span markdown="0">\(m\)</span>，然后求

<div class="study-equation">
\[
\inf_{\mathbb E[X_T]=m}\operatorname{Var}(X_T).
\]
</div>

在约束面上，方差就是 <span markdown="0">\(\mathbb E[(X_T-m)^2]\)</span>。要把约束也放进求解过程，可引入乘子 <span markdown="0">\(\eta\)</span>。对任一可行交易产生的终端财富，下式成立：

<div class="study-equation">
\[
\mathbb E[(X_T-m)^2]-2\eta(\mathbb E[X_T]-m)
=\mathbb E[(X_T-(m+\eta))^2]-\eta^2.
\]
</div>

因此，在乘子法适用时，每固定一个 <span markdown="0">\(\eta\)</span>，内层就是用给定初资追踪一个**常数支付** <span markdown="0">\(m+\eta\)</span> 的均方对冲。再调节 <span markdown="0">\(\eta\)</span>，使最优财富的期望恰好等于 <span markdown="0">\(m\)</span>。改变 <span markdown="0">\(m\)</span>，就能画出可达期望与最小方差之间的关系，并取其有效部分。若 <span markdown="0">\(H\)</span> 是方差互换这样的随机支付，则要拟合它在每种市场情形下的金额。两份终端财富即使均值、方差相同，与 <span markdown="0">\(H\)</span> 的协方差也可能不同，因而对冲效果不同。

另一个容易混用的概念是**误差的方差**。固定头寸时，允许自由选择现金就有 <span markdown="0">\(\inf_x\mathbb E[(H-G_T-x)^2]=\operatorname{Var}(H-G_T)\)</span>。这解释了文献为何有时把同时优化现金和头寸的均方对冲称为“方差最优对冲”。它的评价对象仍是负债扣除交易收益后的余额。

Shen 与 Zou 提供了 Hawkes 市场中投资组合选择的例子。模型允许一只资产跳价后，本资产及其他资产的跳跃强度都上升。作者通过随机最大值原理、倒向方程和线性二次控制，用一个非局部偏微分方程刻画有效策略与有效前沿。这里需要解释的是给定期望收益所需承担的最小财富方差；下面两篇对冲论文需要解释的是给定支付还剩多少复制误差。[Shen 与 Zou（2022），SIAM Journal on Financial Mathematics](https://doi.org/10.1137/20M1320560)

## MOR 的方差互换：一只期权能补上什么？
{: #semistatic}

Callegaro、Di Tella、Ongarato 与 Sgarra 在 Heston 型连续随机方差之外加入了一个单独的 Hawkes 跳跃强度。每次事件都使对数股价跳变，并以一个正的随机幅度抬高后续事件强度；事件之间，强度以指数速度向基准水平回复。若把第 <span markdown="0">\(i\)</span> 次事件的时间记为 <span markdown="0">\(\tau_i\)</span>、强度的向上跳幅记为 <span markdown="0">\(J_i\)</span>，这段历史对下一刻事件率的作用可以直接写出来：

<div class="study-equation">
\[
\lambda_{t-}=\bar\lambda+(\lambda_0-\bar\lambda)e^{-\kappa t}
+\sum_{0\,\lt\,\tau_i\,\lt\,t}J_i e^{-\kappa(t-\tau_i)},\qquad J_i>0.
\]
</div>

几次事件挨得很近，较早的冲击还没衰减，新的冲击又叠了上来。由于衰减是指数型的，计算未来分布时可将整段历史压缩为当前强度。再加上当前对数价格和方差，就得到一个三维仿射模型，条件变换可由 Riccati 常微分方程计算。[原文式 (7)、定理 1 和推论 1](https://doi.org/10.1287/moor.2024.0804)

作者允许沿途买卖股票，同时在期初选择一篮子欧式期权的数量并持有至到期，这就是**半静态对冲**。先对方差互换和每一只期权分别做股票对冲，把各自留下的终端残差写成 <span markdown="0">\(L_T^0,L_T^1,\ldots,L_T^d\)</span>。令 <span markdown="0">\(A=\mathbb E^Q[(L_T^0)^2]\)</span>，<span markdown="0">\(b\)</span> 收集期权残差与互换残差的协方差，<span markdown="0">\(C\)</span> 是期权残差的协方差矩阵。买入数量向量 <span markdown="0">\(n\)</span> 后，只需最小化

<div class="study-equation">
\[
\mathbb E^Q\!\left[\left(L_T^0-\sum_{j=1}^d n_jL_T^j\right)^2\right]
=A-2n^\top b+n^\top Cn.
\]
</div>

若 <span markdown="0">\(C\)</span> 可逆，最优数量为 <span markdown="0">\(C^{-1}b\)</span>，误差减少 <span markdown="0">\(b^\top C^{-1}b\)</span>。只买一种期权时，这就是把互换残差对期权残差做一次一元回归。哪怕某只期权与互换的总支付高度相关，如果这层相关主要来自两者都能用股票对冲的部分，它给组合增加的帮助仍然很小。定理 2 将这套残差回归所需的量及动态股票头寸，化为该模型下可计算的表达式。[原文式 (27)–(32)、定理 2](https://doi.org/10.1287/moor.2024.0804)

在第 7 节的一年期算例中，作者从执行价 100 的一只看涨期权开始，逐步增加执行价，最多用 21 只。按文中图 2，相对只动态交易股票，加入第一只期权就使**均方误差约下降 85%**，增加至约十只以后改善渐趋平缓。扩大可选工具集合在理论上只能使最优误差下降或持平；85% 的幅度则取决于该算例的参数、执行价和支付。[第 7 节，表 2–3、图 2](https://doi.org/10.1287/moor.2024.0804)

## 粗糙 Hawkes–Heston：近似头寸放回原市场，还差多少？
{: #rough}

Yingli Wang 与 Xiaoyu Wang 考虑欧式看涨期权 <span markdown="0">\(H=(S_T-K)^+\)</span>，交易工具是股票和现金。模型中同一带标记事件进入股票收益和方差驱动，历史事件通过 Volterra 核继续影响未来。一般需要保留过去的驱动历史才能计算条件分布。作者先对指数型支付求 GKW 投影，把连续波动和共同跳跃对协方差的贡献都计入股票头寸，再用傅里叶反演将这些头寸合成为看涨期权的半显式对冲策略。[定理 3.1、推论 3.3、定理 3.5 和推论 3.6](https://arxiv.org/html/2609.08541v1)

计算的难处在于记忆核可以在零点奇异，最新发生的事件恰好位于最难逼近的一段。作者保留同一股票、同一方差驱动和同一信息流，只正则化计算头寸所用的核，并严格使用交易前的历史。这样得到的近似持仓 <span markdown="0">\(\vartheta^n\)</span> 能直接在原股票上交易。与精确头寸 <span markdown="0">\(\vartheta^*\)</span> 的距离由 <span markdown="0">\(\mathbb E^Q\int_0^T|\vartheta_t^n-\vartheta_t^*|^2\,d\langle S\rangle_t\)</span> 衡量。股票波动更大的时段，相同的持仓偏差会带来更大的交易误差。[第 4 节，定理 4.3](https://arxiv.org/html/2609.08541v1#S4)

设 <span markdown="0">\(x^*\)</span> 和 <span markdown="0">\(\varepsilon_*^2\)</span> 是最优初资与最小均方误差，<span markdown="0">\(x_n\)</span> 是近似初资。前面的正交分解在这里给出一个直接的检验：

<div class="study-equation">
\[
\mathbb E^Q[(H-x_n-G_T(\vartheta^n))^2]
=\varepsilon_*^2+(x_n-x^*)^2
+\mathbb E^Q\!\int_0^T|\vartheta_t^n-\vartheta_t^*|^2\,d\langle S\rangle_t .
\]
</div>

定理 4.3 先在紧的傅里叶频率区间上证明持仓收敛。对看涨期权，推论 4.4 再让频率截断与核近似配合，证明初资与持仓收敛，整个交易期间的累计收益在均方上也一致收敛。上式右侧后两项因此消失，第一项仍是市场工具留下的最优残差。[推论 4.4，式 (70)](https://arxiv.org/html/2609.08541v1#S4.E70)

回到最初的问题。要判断是否值得多买一只期权，可以像 MOR 论文那样检查它与负债在股票对冲后的残差协方差。要判断一个更容易计算的头寸能否实际使用，可以像 Wang 与 Wang 那样，把它放回原股票、用同一笔负债结算，衡量它比最优对冲多付了多少误差。两种计算都从同一个平方损失出发，一种改变可交易的工具，另一种衡量使用近似策略的代价。

**两篇主文献的版本**　Callegaro 等的 *Semistatic Variance-Optimal Hedging with Self-Exciting Jumps* 于 2024 年投稿，2025 年 9 月 15 日在线发表，正式刊于 2026 年 *Mathematics of Operations Research* 51(3), 2495–2524。Wang 与 Wang 的 *Variance-Optimal Hedging in the Rough Hawkes–Heston Model* 此处采用 2026 年 9 月 8 日提交的 arXiv v1。[MOR 卷期目录](https://pubsonline.informs.org/toc/moor/51/3) · [arXiv 版本记录](https://arxiv.org/abs/2609.08541v1)
