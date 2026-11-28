---
title: "每一步都抽一个动作，能走出连续时间的松弛轨迹吗？"
date: 2026-11-27
lang: zh-CN
permalink: /blog/mixed-policies-relaxed-controls/
categories: [blog]
reading_pdf: /files/mixed-policies-relaxed-controls/reading-notes.pdf
excerpt: "从一次买卖弄懂状态、策略和价值函数，再用快速切换的持仓解释松弛控制。沿着论文前四节的文献脉络，读懂强收敛定理，并复现三组数值实验。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

设想沿着同一条市场价格路径做两次计算。第一次，交易者每隔一小段时间抛一次硬币，决定做多还是做空。第二次，直接按这枚硬币的概率算出平均系数，用一个连续时间方程计算财富。交易越来越频繁，两条财富曲线会逐渐重合吗？如果只比较到期财富的分布，答案又会怎样？

Carmona 与 Laurière（2026 SIAM Review）分别考察了这两个问题。动作只改变状态的平均变化率时，在文中的条件下，逐步抽样的轨迹可以追上平均方程。动作还改变状态怎样波动时，即使终点分布算对，轨迹之间仍可有持续的偏差。要读懂这一区别，可以先用一次买卖分清**做了什么、按什么规则做、怎样评价这条规则**。后半篇再用 Python 独立复现论文的三组实验。[期刊原文](https://epubs.siam.org/doi/10.1137/25M1782856) · [本文 PDF](/files/mixed-policies-relaxed-controls/reading-notes.pdf)

**第一次读强化学习**　[从一次买卖认识 MDP 和价值函数](#basics) · [松弛控制的定义和例子](#relaxed-control) · [论文前几节的文献地图](#literature) · [网格上的动作如何执行](#execution)

**接着读论文与实验**　[误差递推](#drift) · [波动率反例](#volatility) · [三组实验](#experiments) · [核对两列数字](#columns) · [投资模型](#portfolio) · [复现材料与原文阅读顺序](#reproduction)

## 1. 从一次买卖认识强化学习
{: #basics}

假设你持有 1 股股票，希望收盘时持有 2 股。为方便手算，今天只允许下一笔单，要么买 1 股，要么卖 1 股。收盘时，以“实际持仓与目标持仓之差的平方”计成本。这是一个教学例子，先把价格变化放在一旁。

| 概念 | 在这笔交易中是什么意思？ |
|---|---|
| 状态（state） | 下单前持有几股。今天的状态是 1。 |
| 动作（action） | 此刻真正下出的指令。买入记为 <span markdown="0">\(+1\)</span>，卖出记为 <span markdown="0">\(-1\)</span>。 |
| 环境与转移（transition） | 环境按指令更新持仓。从 1 出发，买入后变成 2，卖出后变成 0。若成交有随机性，转移规则给出下一持仓的概率分布。 |
| 成本或奖励（cost / reward） | 买入的终端成本为 <span markdown="0">\((2-2)^2=0\)</span>，卖出的成本为 <span markdown="0">\((0-2)^2=4\)</span>。论文用成本最小化。若以成本的相反数为奖励，目标就写成奖励最大化。 |
| 策略（policy） | 面对各个可能状态时怎样下单的一套规则。例如“低于目标就买”，或“低于目标时以 <span markdown="0">\(\tfrac34\)</span> 的概率买”。 |

当给定**当前状态和当前动作**足以确定下一状态的条件分布时，这样的模型叫作**马尔可夫决策过程**（MDP）。在多步交易里，若昨天的某项信息仍影响明天的成交概率，就需要把这项信息也记入状态，才能使用这个描述。只看持仓是本例的简化。

现在可以手算**策略的价值**。假设你在当前状态以 <span markdown="0">\(\tfrac34\)</span> 的概率买、<span markdown="0">\(\tfrac14\)</span> 的概率卖，这条固定策略的期望成本就是 <span markdown="0">\(\tfrac34\times 0+\tfrac14\times 4=1\)</span>。如果可以在所有策略里挑一条，始终买入就能达到成本 **0**。前一个数回答“按这条策略交易，平均会怎样”，后一个数回答“最好的规则能做到什么”。用成本记号，前者可写作 <span markdown="0">\(J^\pi\)</span>，后者就是**最优价值函数**在当前状态的取值 <span markdown="0">\(V(1)\)</span>。多步问题还要把今后各期成本和终端成本一起算进来，必要时对较远的成本折现。

离散时间的 **<span markdown="0">\(Q\)</span> 函数**把第一步单独拎出来。<span markdown="0">\(Q^\pi(x,a)\)</span> 的意思是“在状态 <span markdown="0">\(x\)</span> 先指定动作 <span markdown="0">\(a\)</span>，以后按策略 <span markdown="0">\(\pi\)</span> 行事，预期累计成本是多少”。在这个一步例子里，买和卖的 <span markdown="0">\(Q\)</span> 值分别是 0 和 4。若后续也采用最优决策，就得到最优动作价值 <span markdown="0">\(Q^*\)</span>。多步问题中的**贝尔曼原理**，就是把今天的成本和下一状态的未来价值接起来。原文第 2.1 节的式 (2.1) 正是在定义这样的最优价值。

那么什么时候需要**学习**？刚才的成本和转移规则都已知，可以直接算答案。若成交规律未知，你可以记录一系列“状态、动作、得到的奖励、下一状态”，利用这些交互样本估计各动作的长期表现，逐步改进策略。试一试尚不了解的动作叫**探索**，采用目前估计表现最好的动作叫**利用**。有些强化学习方法先从数据学环境模型，有些直接估计价值或策略。本文要追问的是更靠前的一步：即便策略已经给定，照它去抽动作，计算机会生成怎样的轨迹？

## 2. “混合”与“松弛”到底指什么？
{: #relaxed-control}

**先分清规则、分布和一次动作。** “反馈”意思是看当前状态再作决定。一条确定性反馈策略在给定时刻和状态下指定一个动作。混合策略（mixed policy，也叫随机策略）则指定动作的概率分布。在上例中，<span markdown="0">\(\pi\)</span> 是整套下单规则。给定当前状态后，规则给出“买的概率 <span markdown="0">\(\tfrac34\)</span>、卖的概率 <span markdown="0">\(\tfrac14\)</span>”，今天真正执行的仍是买或卖中的一个。交易者抽动作所用的随机数，与市场本身的随机冲击是两个来源。即使采用确定性策略，市场依然可以随机波动。

**松弛控制（relaxed control）的定义。** 设 <span markdown="0">\(A\)</span> 为所有允许动作的集合。严格控制在时刻 <span markdown="0">\(t\)</span> 取一个具体动作。松弛控制在时刻 <span markdown="0">\(t\)</span> 取 <span markdown="0">\(A\)</span> 上的一整个概率分布，记作 <span markdown="0">\(\mu_t\)</span>。它可以根据截至 <span markdown="0">\(t\)</span> 已观察到的信息变化，不能预先使用未来信息。原文关注的马尔可夫反馈形式是 <span markdown="0">\(\mu_t=\pi(t,X_t)\)</span>，即从当前时刻和状态读出这个分布。若 <span markdown="0">\(\mu_t\)</span> 把全部概率放在一个动作 <span markdown="0">\(a\)</span> 上，就恢复严格动作。这个特殊分布叫**狄拉克测度**，记作 <span markdown="0">\(\delta_a\)</span>。动作有有限多个可能值时，只需列出各自的概率，无须引入概率密度。

<div class="study-equation">
\[
a_t\in A,\qquad \mu_t\in\mathcal P(A),\qquad
\mu_t=\tfrac34\delta_{+1}+\tfrac14\delta_{-1}.
\]
</div>

左边的 <span markdown="0">\(A\)</span> 是动作集合，中间的 <span markdown="0">\(\mathcal P(A)\)</span> 是这个集合上所有概率分布构成的空间，右边是“按 3 比 1 的概率买或卖”的具体例子。原文还把各时刻的分布合起来写成时间–动作测度 <span markdown="0">\(\mu_t(da)\,dt\)</span>，记录在每段时间给各个动作分配了多少权重。若要把整段期限上的测度归一化为概率测度，就再除以期限 <span markdown="0">\(T\)</span>。

分布怎样进入方程？在原文第 3.2 节只有漂移受控的情形，分别对**状态的瞬时平均变化率** <span markdown="0">\(b\)</span> 和**单位时间成本** <span markdown="0">\(f\)</span> 按动作分布取平均：

<div class="study-equation">
\[
\bar b(t,x,\mu)=\int_A b(t,x,a)\,\mu(da),\qquad
\bar f(t,x,\mu)=\int_A f(t,x,a)\,\mu(da).
\]
</div>

这里的积分就是概率加权平均。若以 <span markdown="0">\(\tfrac34\)</span>、<span markdown="0">\(\tfrac14\)</span> 的概率取 <span markdown="0">\(+1\)</span>、<span markdown="0">\(-1\)</span>，且变化率等于动作，那么平均变化率是 <span markdown="0">\(\tfrac12\)</span>。如果成本等于动作的平方，平均成本却是 1，而把平均动作 <span markdown="0">\(\tfrac12\)</span> 平方只得到 <span markdown="0">\(\tfrac14\)</span>。这解释了为什么要对**每个动作产生的后果**分别取平均。若动作还影响波动率，要保留局部方差或协方差，就须对波动系数的平方或矩阵乘积取平均，后面的反例会具体说明。

**为什么要允许控制取一个分布？** 仍用持仓做例子。现在你已经持有 2 股，希望在整个交易时段都保持在 2 附近。假设交易装置只有两档速度，每单位时间增持 1 股或减持 1 股，没有停档。把偏离 2 的平方按时间累加作为总成本。先增持很短的一段时间，再减持同样久，然后反复切换，持仓就沿着目标上方的一条小锯齿线运动。每段长 <span markdown="0">\(h\)</span>，偏差最多 <span markdown="0">\(h\)</span>，在期限 <span markdown="0">\(T\)</span> 内总成本至多为 <span markdown="0">\(Th^2\)</span>。把 <span markdown="0">\(h\)</span> 缩小，成本可以任意接近零。但任何严格控制要让成本恰为零，都得使持仓始终等于 2，这又要求变化速度为零。

松弛控制允许各给两档速度一半权重，平均速度恰为零，于是这个极限方案在扩大的控制集合中真的达到了零成本。这说明了经典控制文献为什么关心**紧化**：一列越来越好的控制，其极限仍能作为一个允许的控制。在适当条件下，**颤振引理**（chattering lemma）说明，可以用一列快速切换的严格控制逼近松弛控制。结合相应的成本连续性，严格问题和松弛问题可以具有相同的最优值。教学用的小锯齿是一列刻意安排好的控制。RL 软件每步用新的独立随机数，按当前状态抽取动作。由于状态受以前的动作影响，执行的动作之间仍可能有关联。这一列控制能否逼近、以多快的速度逼近，仍需证明。

## 3. 原文前几节的文献回顾在争论什么？
{: #literature}

下文的方括号沿用原刊参考文献编号。引言（824–826 页）串起两条原本目的不同的研究线。第 2 节先写单个动作控制系统的方式，第 3 节再把动作空间扩大到概率分布。把这个顺序理清，就能看出作者为什么还需要第 4 节的可测性讨论和第 5 节的收敛定理。

**离散时间 RL 关心怎样从尝试中学到好的决策。** Bertsekas 与 Shreve（1996 Athena Scientific 重印本）[6] 从随机控制建立离散决策模型。Sutton 与 Barto（2018 MIT Press，第 2 版）[38] 从智能体与环境的交互解释状态、回报、价值和探索。Watkins 与 Dayan（1992 *Machine Learning*）[46] 的 Q-learning 则给出了从样本更新状态–动作价值的经典方法。若某个动作一直没试过，拿它同当前偏好的动作比较就缺少数据。这是应用中让策略保留抽样机会的一个理由。[Bertsekas 与 Shreve 的专著](https://web.mit.edu/dimitrib/www/SOC_1978.pdf) · [Sutton 与 Barto 的教材](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) · [Watkins 与 Dayan 的 Q-learning](https://doi.org/10.1007/BF00992698)

**经典控制关心最优解能否取到。** Young（1969 W. B. Saunders）[51] 用时间与动作上的测度描述快速振荡留下的极限。直观地说，可以记下每一小段时间里各个动作占了多少，而不必追踪每一次切换。Fleming 与 Nisio（1984 *Nagoya Math. J.*）[16] 研究随机松弛控制，El Karoui、Nguyen 与 Jeanblanc-Picqué（1987 *Stochastics*）[14] 用紧化方法处理受控扩散的存在性。这就是上一个持仓例子的数学背景。数据尚未出现，松弛控制就已经有充分的引入理由。[Fleming 与 Nisio](https://doi.org/10.1017/S0027763000020742) · [El Karoui 等](https://doi.org/10.1080/17442508708833443)

**连续时间 RL 把分布用于探索。** Doya（2000 *Neural Computation*）[13] 和 Munos（2000 *Machine Learning*）[34] 都研究了连续状态和时间中的强化学习。对本文关系尤其直接的是 Wang、Zariphopoulou 与 Zhou（2020 JMLR）[44] 的探索性随机控制框架。除了原有回报，他们还奖励策略的**熵**。对买卖两个动作，熵在各占一半时最大，概率集中到单一动作时最小，所以奖励熵会给尝试其他动作留下空间。作者在其线性二次模型中导出高斯最优探索策略。这里有两个独立的建模选择：松弛控制规定“可以选一个分布”，熵项规定“如何评价这个分布”。Carmona 与 Laurière 的收敛定理直接给定策略，无须先求熵正则化问题的最优解。[Doya](https://doi.org/10.1162/089976600300015961) · [Munos](https://doi.org/10.1023/A:1007686309208) · [Wang、Zariphopoulou 与 Zhou](https://www.jmlr.org/papers/v21/19-144.html)

**从学策略走到执行策略，分歧才显现。** Jia 与 Zhou（2023 JMLR）[27] 研究连续时间的 q-learning。直觉上，强制执行某个动作的时段趋于零时，选它一次带来的总价值差也趋于零；把差异按短时段长度缩放，才显出这个动作的瞬时优劣，这就是小写 <span markdown="0">\(q\)</span> 的出发点。Carmona 与 Laurière 指出，用大量独立轨迹解释平均模型 [44]，与让一个智能体沿一条市场路径不断抽样，是两个不同的极限。Szpruch、Treetanthiploet 与 Zhang（2024 SICON）[40] 讨论了连续时间逐点抽样的困难，转向有限网格上的执行。Jia 与 Zhou（2025 JMLR 勘误）随后说明了 [27] 中连续独立抽样的可测性缺口，并用离散时刻抽样的过程重新表述相关鞅刻画。[Jia 与 Zhou](https://www.jmlr.org/papers/v24/22-0755.html) · [作者勘误](https://jmlr.org/papers/volume24/22-0755/erratum.pdf) · [Szpruch 等](https://doi.org/10.1137/22M1515744)

**两种网格做法回答了互补的问题。** Jia、Ouyang 与 Zhang（2026 SICON，原刊 [26] 引用 2025 年预印本） 在网格点抽动作，区间内保持该动作，物理状态仍在连续时间演化。他们量化弱误差，在波动率不受控时也给出路径结果。Carmona 与 Laurière 让抽样端的状态本身按 Euler 网格更新，问题便具体成“共用环境噪声时，所有网格点里最大的轨迹差有多大”。这个执行问题也出现在投资组合里。Wang 与 Zhou（2020 MF）[45] 研究连续时间均值–方差投资，Wu 与 Li（2024 JEDC）[49] 将其推广到状态切换市场。[Jia、Ouyang 与 Zhang](https://doi.org/10.1137/25M1742199) · [Wang 与 Zhou 的投资模型](https://doi.org/10.1111/mafi.12281) · [Wu 与 Li 的状态切换模型](https://doi.org/10.1016/j.jedc.2023.104787)

引言还列出五项平均场研究。Frikha 等（2025 JMLR）[18] 用 actor–critic 求解平均场控制，Na Li、Xun Li 与 Zuo Quan Xu（2025 IEEE TAC）[31] 讨论线性二次平均场控制的策略迭代，Liang、Chen 与 Jing（2024 *Appl. Math. Optim.*）[32] 则研究平均场博弈。沿着连续时间 q-learning，Wei 与 Yu（2025 *Appl. Math. Optim.*）[47] 讨论平均场控制，Wei、Yu 与 Yuan（2024 arXiv 预印本）[48] 给出兼顾平均场博弈和控制的框架。[Frikha 等](https://www.jmlr.org/papers/v26/23-0345.html) · [Na Li、Xun Li 与 Zuo Quan Xu](https://doi.org/10.1109/TAC.2024.3494656) · [Liang、Chen 与 Jing](https://doi.org/10.1007/s00245-024-10138-1) · [Wei 与 Yu](https://doi.org/10.1007/s00245-024-10205-7) · [Wei、Yu 与 Yuan](https://arxiv.org/abs/2407.04521)

## 4. 给定同一个混合策略，实际执行了什么？
{: #execution}

现在把“抽一个动作”和“把分布交给方程”放在同一条时间轴上。原文 §2.2 用随机微分方程（SDE）描述连续时间的状态。用 <span markdown="0">\(b\)</span> 表示漂移，即状态在当前位置的平均变化率，用 <span markdown="0">\(\sigma\)</span> 表示波动率，即环境冲击对状态的影响大小。符号 <span markdown="0">\(\Delta W\)</span> 表示这一小段时间共同经历的布朗冲击，均值为零，方差等于这段时间的长度。控制器抽取动作的时候，还会使用一个独立于环境的新随机数。若要寻求最优控制，对连续时间模型使用贝尔曼原理，会引出描述最优价值的 Hamilton–Jacobi–Bellman（HJB）方程。本文下面固定策略，只需比较状态怎样演化。

先看只有漂移受控的情形。记时间步长为 <span markdown="0">\(h\)</span>，抽样轨迹为 <span markdown="0">\(\widehat X\)</span>，松弛方程的 Euler 轨迹为 <span markdown="0">\(Y\)</span>。前者每步抽取动作 <span markdown="0">\(A\)</span>，后者在自己的当前状态处对漂移取策略平均。省略系数的显式时间变量，两套更新可以并排写成

<div class="study-equation">
\[
\begin{aligned}
\widehat X_{n+1}
 &=\widehat X_n+b(\widehat X_n,A_n)h+\sigma(\widehat X_n)\Delta W_n,\\
Y_{n+1}
 &=Y_n+\bar b(Y_n)h+\sigma(Y_n)\Delta W_n,\\
\bar b(x)&=\int b(x,a)\,\pi(x;da).
\end{aligned}
\]
</div>

两式中出现的是同一个 <span markdown="0">\(\Delta W\)</span>。第一条用实际抽到的动作更新，第二条把当前状态下各动作的漂移按概率加权再更新。因为两条轨迹沿途可能已经不同，每条轨迹都要用自己的当前状态查询同一条反馈规则。

原文第 4 节追问，能否直接在每个实数时刻独立抽一次动作，再把它代进连续时间积分。在有限网格上，一步生成一个随机数就够了。如果要为不可数多个时刻都指定一枚独立硬币，还必须保证由此得到的动作过程可以用于时间积分和随机积分。数学上，这涉及**可测性**。作者考察的 Fubini 扩张，在确定的分布随时间变化这一特例里，能实现较弱的“几乎处处两两独立”。这仍没有给出一个面对随机状态历史时会按所需条件分布抽样的通用程序。网格方法把抽样放在有限个时刻，再研究网格趋细后的结果。

## 5. 为什么表 1 的斜率接近 <span markdown="0">\(-1\)</span>？
{: #drift}

先不看定理，直接算论文的第一个实验。漂移等于动作，波动率恒为 0.1。策略在状态 <span markdown="0">\(x\)</span> 处的动作均值是 <span markdown="0">\(1-x\)</span>，标准差记为 <span markdown="0">\(s\)</span>。令 <span markdown="0">\(Z\)</span> 为本步新抽的标准正态变量，则执行动作是 <span markdown="0">\(1-\widehat X+sZ\)</span>。两条轨迹共用初值和布朗增量。相减之后，市场噪声**逐步精确抵消**，状态之差只剩下

<div class="study-equation">
\[
D_{n+1}=(1-h)D_n+hsZ_n,\qquad
D_n=\widehat X_n-Y_n,\qquad D_0=0.
\]
</div>

这行式子给了我们两条线索。第一，每步抽样造成的扰动乘的是 <span markdown="0">\(h\)</span>。在固定期限 <span markdown="0">\(T=Nh\)</span> 内，把中心化增量的方差加起来，上界是常数乘 <span markdown="0">\(Nh^2=Th\)</span>。所以平方误差按步长衰减是自然的。第二，整条差分路径都正比于 <span markdown="0">\(s\)</span>。只要初值相同，无论共同初值是多少，最大平方差都正比于动作方差。这让我们可以从表 1 反推动作的离散程度。

定理 5.2 处理更一般的系数和固定马尔可夫反馈策略。主要条件包括漂移有界、系数和策略对状态具有 Lipschitz 正则性、对时间具有 <span markdown="0">\(\tfrac12\)</span>-Hölder 正则性，且动作只进入漂移。作者先用平均系数的 Euler 过程逼近连续解 <span markdown="0">\(X\)</span>，再比较两套 Euler 轨迹。每步“抽样漂移减条件均值”形成鞅差，Doob 最大不等式控制整段网格上的最大误差，离散 Gronwall 不等式控制反馈误差的传播。最终得到

<div class="study-equation">
\[
\left(\mathbb E\max_{0\le n\le N}
  |X_{t_n}-\widehat X_n|^2\right)^{1/2}\le C N^{-1/2}.
\]
</div>

读图时要留意平方根。定理左侧开了方，而且参照对象是连续解。数值实验比较同一网格上的两套 Euler 路径，画的是最大差的平方再取期望，对应式 (5.18)。因此图上的参照斜率为 **<span markdown="0">\(-1\)</span>**。这里策略从头到尾保持固定，实验检验的是策略执行的误差。

## 6. 终点分布对了，路径为什么仍然对不上？
{: #volatility}

命题 5.5 的例子取到期时间为 1、漂移为 0，用动作 <span markdown="0">\(A\)</span> 作为波动率。每步都从 <span markdown="0">\([0,1]\)</span> 上独立均匀抽样，整列动作也与布朗运动 <span markdown="0">\(W\)</span> 独立。离散执行的终点是各步 <span markdown="0">\(A\)</span> 乘布朗增量的和。由于动作二阶矩为 <span markdown="0">\(\tfrac13\)</span>，具有正确局部方差的连续状态可以写为 <span markdown="0">\(W/\sqrt{3}\)</span>。若两者共用同一条 <span markdown="0">\(W\)</span>，则布朗增量的正交性给出

<div class="study-equation">
\[
\begin{aligned}
\mathbb E\left|\sum_{n=0}^{N-1} A_n\Delta W_n-\frac{W_1}{\sqrt3}\right|^2
 &=\frac1N\sum_{n=0}^{N-1}\mathbb E(A_n-1/\sqrt3)^2\\
 &=\frac23-\frac1{\sqrt3}\approx0.089316 .
\end{aligned}
\]
</div>

这个数字对**每一个** <span markdown="0">\(N\)</span> 都成立。上一节的动作随机性乘 <span markdown="0">\(h\)</span>，这里它乘大小约为 <span markdown="0">\(\sqrt h\)</span> 的布朗增量。在整个期限内累加，随机系数留下的变差仍是常数量级。

再从另一个角度算一次。给定全部动作后，离散终点服从零均值正态分布，条件方差是各步动作平方的算术平均。大数律使这个平均趋向 <span markdown="0">\(\tfrac13\)</span>，所以终点分布确实趋于 <span markdown="0">\(W_1/\sqrt{3}\)</span> 的分布。两件事可以同时成立：到期财富的直方图越来越像，沿同一条市场路径计算出的财富差却不趋于零。用独立随机数生成两组直方图，会完全看不到这个区别。

## 7. 三组实验如何放在一起读？
{: #experiments}

论文取期限 <span markdown="0">\(T=5\)</span>，步数从 10 开始逐次翻倍，直到 1280。每对轨迹使用相同的市场冲击。对每一对先取所有网格点上的最大平方差，再对模拟路径取平均。记这一统计量为

<div class="study-equation">
\[
E_N=\mathbb E\!\left[\max_{0\le n\le N}
           |Y_n-\widehat X_n|^2\right].
\]
</div>

| 实验 | 动作怎样影响状态 | 加密网格时观察什么 |
|---|---|---|
| 1 | 线性漂移 <span markdown="0">\(b=a\)</span>，波动率 0.1 | 用上面的差分递推直接核对平方误差的衰减速度 |
| 2 | 有界漂移 <span markdown="0">\(b=\tanh(a)\)</span>，波动率 0.1 | 对非线性漂移取平均后，误差是否仍接近 <span markdown="0">\(1/N\)</span> |
| 3 | <span markdown="0">\(b=\tanh(a)\)</span>，波动率 <span markdown="0">\(0.1+ca\)</span> | 增大动作对波动率的影响，观察细网格端的误差 |

<figure>
  <a href="/files/mixed-policies-relaxed-controls/trajectories.png"><img src="/files/mixed-policies-relaxed-controls/trajectories.png" alt="线性漂移在 100 和 1000 步下的四组配对轨迹，以及非线性漂移在 1000 步下的配对轨迹"></a>
  <figcaption>图 1　本次模拟的四组配对轨迹。同色实线逐步抽取动作，虚线使用平均漂移。在左、中两幅图中，每十个细网格布朗增量之和恰好是一个粗网格增量。沿同一种颜色看，1000 步时两条轨迹贴得更近。点击图可放大。</figcaption>
</figure>

实验 1 和 2 中，取原刊各表的八个误差均值，在双对数坐标上重做带截距的线性回归，斜率分别为 <span markdown="0">\(-0.9672\)</span> 和 <span markdown="0">\(-0.9546\)</span>。从模型重新抽样得到 <span markdown="0">\(-0.9674\)</span> 和 <span markdown="0">\(-0.9538\)</span>。到 1280 步时，实验 2 的原刊误差为 0.00331，本次为 0.003316。非线性漂移的策略积分使用十点 Gauss–Hermite 求积。这个例子尤其适合与定理对读，因为双曲正切有界，而实验 1 的线性漂移配高斯动作，超出了定理所列的全局有界漂移条件。

## 8. 受控波动率的两列数字对应哪种公式？
{: #columns}

实验 3 比较两个松弛波动率。记动作的条件均值为 <span markdown="0">\(\mu=1-x\)</span>，标准差为 <span markdown="0">\(s\)</span>。式 (7.1) 直接平均带符号的波动率，式 (7.5) 先平均局部方差再开平方。程序中分别使用下面两式。

<div class="study-equation">
\[
\begin{aligned}
r_{\rm mean}(x)&=0.1+c\mu, &&\text{(7.1)}\\
r_{\rm rms}(x)&=\sqrt{(0.1+c\mu)^2+c^2s^2}. &&\text{(7.5)}
\end{aligned}
\]
</div>

取 <span markdown="0">\(c=0.20\)</span>。下表保留原刊表 3、表 4 的标签，复现列始终按上面两行公式命名。

| 指标 | 原刊 (7.1) | 复现 (7.1) | 原刊 (7.5) | 复现 (7.5) |
|---|---:|---:|---:|---:|
| 10 步的最大平方差均值 | 0.430 | 0.40695 | 0.408 | 0.42963 |
| 160 步的最大平方差均值 | 0.114 | 0.08715 | 0.0871 | 0.11404 |
| 1280 步的最大平方差均值 | 0.0982 | 0.07082 | 0.0708 | 0.09871 |
| 八个网格的拟合斜率 | <span markdown="0">\(-0.290\)</span> | <span markdown="0">\(-0.3503\)</span> | <span markdown="0">\(-0.350\)</span> | <span markdown="0">\(-0.2889\)</span> |

<figure>
  <a href="/files/mixed-policies-relaxed-controls/errors.png"><img src="/files/mixed-policies-relaxed-controls/errors.png" alt="误差的双对数图。左图的模拟与原刊点重叠，中图的模拟点与另一种颜色的原刊点接近，右图显示控制强度增大时曲线趋平"></a>
  <figcaption>图 2　实线圆点为独立模拟，虚线空心方框为原刊误差均值。中图颜色按公式配对。右图固定使用式 (7.5)，比较四种控制强度。点击图可放大。</figcaption>
</figure>

中图值得单独看。把复现的 (7.1) 与原刊的 (7.5) 逐点交叉对照，八个网格的最大相对差为 **0.69%**。反向交叉对照，最大相对差为 **0.79%**。控制强度减为 0.10 时也能看到这个现象。原刊给两式的斜率依次为 <span markdown="0">\(-0.588\)</span>、<span markdown="0">\(-0.612\)</span>，复现给出 <span markdown="0">\(-0.6120\)</span>、<span markdown="0">\(-0.5885\)</span>。这样的对应值得核查表头或作图标签。由于误差表所用的初值分布未披露，也未查到作者的实验脚本，这里保留为**独立复现中的疑问**。[逐网格误差及蒙特卡洛标准误](/files/mixed-policies-relaxed-controls/errors.csv) · [全部斜率](/files/mixed-policies-relaxed-controls/slopes.csv)

原刊图 4 和本次复现都显示，动作对波动率的影响越大，细网格一端的曲线越平。<span markdown="0">\(-0.29\)</span> 和 <span markdown="0">\(-0.35\)</span> 都是八个有限网格上的拟合数字。仅凭它们，无法断定误差最终会按相应的幂次趋于零。本文第 6 节的解析反例说明，强误差完全可以一直保持为正。

## 9. 投资模型究竟需要匹配哪一种波动？
{: #portfolio}

给定同一状态和同一个布朗增量，选一个松弛波动率 <span markdown="0">\(r\)</span>，本步扩散部分的配对均方差为

<div class="study-equation">
\[
h\,\mathbb E_\pi[(\sigma(A)-r)^2]
=h\left\{\operatorname{Var}_\pi(\sigma(A))
              +(\mathbb E_\pi[\sigma(A)]-r)^2\right\}.
\]
</div>

让这一步的路径误差最小，答案是波动率的算术平均。要让连续状态的局部方差正确，答案则是平均平方后的平方根。这解释了为什么“局部方差正确”与“沿原噪声轨迹更近”是两项独立的检验。上式只比较同一状态的单步扩散增量，不能单凭它推出整段路径最大误差的列序。

回到开头的交易者。设相对财富的市场噪声是 <span markdown="0">\(\sigma\theta\,dW\)</span>，<span markdown="0">\(\theta\)</span> 是从策略抽出的持仓比例。若做多与做空等概率且头寸等大，平均持仓为零，因此财富与市场冲击的瞬时协变为零。但每一个实际头寸都承担风险，财富自身的瞬时方差仍然为正。只写平均头寸乘市场噪声，会丢掉后一个量。

文中式 (7.7) 提供了适合这个问题的表示。令 <span markdown="0">\(m\)</span> 为策略下持仓均值，<span markdown="0">\(v\)</span> 为持仓方差，在扩大后的概率空间中取独立于 <span markdown="0">\(W\)</span> 的布朗运动 <span markdown="0">\(B\)</span>，将相对财富的噪声写成

<div class="study-equation">
\[
\sigma m\,dW+\sigma\sqrt v\,dB .
\]
</div>

第一项保留对原市场的共同暴露，两项合起来给出正确的财富方差 <span markdown="0">\(\sigma^2(m^2+v)\)</span>。这是对松弛状态分布的表示。若还要证明具体的交易执行规则怎样逼近它，就必须写清楚比较的对象：是一条给定市场路径上的财富差，是到期效用的期望，还是财富与市场的联合分布。这三个检验在同一个简单模型中就可以给出不同答案。

## 10. 怎样复现，以及先读原文哪里？
{: #reproduction}

**参数如何确定。** 期限、网格、求积点数和四个控制强度均按期刊第 6 节取值。论文写出了高斯动作的均值，没有给出其数值方差。利用本文第 5 节的差分递推，从表 1 的八个网格分别反推标准差，得到 0.7052–0.7084，故这里采用方差 <span markdown="0">\(\tfrac12\)</span>。误差表的初值分布也没有给出。本次比较了固定、均匀和正态初值后，选取均值为 1、方差为 <span markdown="0">\(\tfrac12\)</span> 的正态初值。这一选择参考了已刊数据，因此表格的接近程度不能唯一确定作者的原始参数。

**重复次数。** 每次运行取 10,000 条路径。线性漂移做 10 次独立重复，其余做 5 次。这样分别对应原文图 1 的专门说明与第 6 节的总体说明。种子为本次自选的 1782856。以受控波动率为例，改成固定初值 1，在 <span markdown="0">\(c=0.2\)</span>、1280 步下，用 3 组各 3500 条路径估得两式误差约为 0.0693 和 0.0872。初值选择对第二列尤其有影响。

**运行程序。** 下载脚本，在安装了 NumPy、SciPy 和 Matplotlib 的 Python 环境执行下列命令，即可生成两幅图、逐点误差、斜率和运行参数。代码属于这次独立复现。核查期刊页、作者公开代码目录和 arXiv v2 的提交源包时，源包中可见 TeX 和七个预先生成的图形 PDF，未找到生成这些图的仿真代码。[复现脚本](/files/mixed-policies-relaxed-controls/reproduce.py) · [本次运行配置](/files/mixed-policies-relaxed-controls/config.json) · [作者代码目录](https://mlauriere.github.io/#codes) · [arXiv 提交源包](https://arxiv.org/src/2504.21793v2)

~~~bash
python reproduce.py --workers 6
~~~

**第一次读原文的顺序。** 先并排读原文 §2.1（827–828 页）和 §3.1（830–831 页），对照同一步怎样从“指定动作”变为“先抽动作”。再读 §2.2（828–829 页）和 §3.2（831–832 页），在式 (3.3)–(3.4) 中找出漂移和成本的两个平均。此时回看引言的文献线索（824–826 页），再读 §4（832–834 页），就能说出作者究竟在质疑哪一种抽样解释。最后读定理 5.2 和命题 5.5，配合 §6 的图 2、图 4 检查“同一条路径”和“同一个分布”的差别。对金融模型有兴趣，还可以接着读 845–847 页的式 (7.1)、(7.5) 和 (7.7)。[期刊原文](https://epubs.siam.org/doi/10.1137/25M1782856)

**论文出处。** René Carmona and Mathieu Laurière, “Reconciling Discrete-Time Mixed Policies and Continuous-Time Relaxed Controls in Reinforcement Learning and Stochastic Control,” *SIAM Review*, 68(4), 823–849, 2026. [DOI 10.1137/25M1782856](https://doi.org/10.1137/25M1782856)
