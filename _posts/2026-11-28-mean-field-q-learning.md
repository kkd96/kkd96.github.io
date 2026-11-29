---
title: "把一项群体策略只试行一分钟，能学到什么？｜平均场强化学习（三）"
date: 2026-11-28 00:00:00 +0000
lang: zh-CN
permalink: /blog/mean-field-q-learning/
categories: [blog]
excerpt: "从最后一分钟的仓位读到避拥实验。用并排动画重放两套独立训练的策略，观察人群如何移动，再由对称核的变分解释群体调度为什么多算一份拥挤成本。"
animation_anchor: mean-field-crowd-replay
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

一群投资者同时改变仓位，只试行一分钟，随后恢复原策略。这一分钟对终端平均财富有什么影响？对终端财富的方差呢？把这笔账算出来，就能理解 Xiaoli Wei 和 Xiang Yu 为什么要给「全体暂时换一种规则」定义连续时间的价值。

**平均场强化学习 · 第三篇**　[第一篇：讲义的 11 格分流](/blog/mean-field-reinforcement-learning/) · [第二篇：连续时间的条件分布](/blog/mean-field-continuous-time/)

如果你是从第一篇的拥堵例子过来的，可以直接看[避拥实验的双屏回放](#mean-field-crowd-replay)，再读[为什么规划者多算了一份拥挤成本](#crowd-variation)和[同一条鞅条件怎样给出两种决策](#wei-yu-yuan)。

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

## Wei、Yu 与 Yuan：同一条鞅条件怎样给出两种决策？
{: #wei-yu-yuan}

想象一条人流密集的近路。你可以问走路的人「别人照旧走，你换这条路划算吗」，也可以问调度者「让一批人改走这条路，所有人的总耗时怎样变」。要用一套评估方法回答两个问题，记录里必须区分**被观察的那个人做了什么**，以及**周围的人按什么规则行动**。这是 Xiaoli Wei、Xiang Yu 与 Fengyi Yuan 的 *Unified continuous-time q-learning for mean-field game and mean-field control problems* 在前文基础上迈出的一步。论文首稿于 2024 年 7 月上传至 arXiv，这里读的是 2026 年 7 月 31 日修订的 v3。[版本记录](https://arxiv.org/abs/2407.04521v3) · [第 4 节原文](https://arxiv.org/html/2407.04521v3#S4)

### 先把一个动作和一整套规则分开记录

把一个人的初始位置记为 <span markdown="0">\(x\)</span>，人群的初始分布记为 <span markdown="0">\(\mu\)</span>。在一个短时间段内，让这个人试动作 <span markdown="0">\(a\)</span>，让人群按规则 <span markdown="0">\(h\)</span> 行动，之后各自恢复基准策略。用 <span markdown="0">\(q_d(t,x,\mu,a,h)\)</span> 表示相应的瞬时打分，省略基准策略参数。它的一部分取决于这个人怎样移动和获得奖励，另一部分取决于人群移动后、他将面对怎样的环境。模型允许个体状态连续波动，也允许它突然跳变。[定义 3.1](https://arxiv.org/html/2407.04521v3#S3.SS2)

举个读公式的小窍门。固定时间、当前分布和基准策略，令 <span markdown="0">\(D(x,a)\)</span> 表示对个体动作的直接打分，令 <span markdown="0">\(K(x;y,b)\)</span> 表示「处在 <span markdown="0">\(y\)</span> 的人使用动作 <span markdown="0">\(b\)</span>，对处在 <span markdown="0">\(x\)</span> 的人的价值变化有多少贡献」。这是为解释论文式 (5.1) 所用的简记。打分的结构就成了

<div class="study-equation">
\[
q_d(x,a,h)=D(x,a)+\int K(x;y,b)\,h(db\mid y)\,\mu(dy).
\]
</div>

现在先看等号右边的积分。若人群照同一套 <span markdown="0">\(h\)</span> 行动，**我**改选另一个 <span markdown="0">\(a\)</span>，这个积分保持原值。反过来，若调度者改变处在 <span markdown="0">\(x\)</span> 的人使用各动作的概率，受影响的还有分布在各个 <span markdown="0">\(y\)</span> 的人。只要分清在给谁打分，下面第 4 节的两条判据就可以直接读出来。[式 (5.1)–(5.5)](https://arxiv.org/html/2407.04521v3#S5)

### 第 4 节如何区分均衡与社会最优？

**平均场博弈（MFG）允许一个人单独偏离。** 给定候选群体策略 <span markdown="0">\(\pi\)</span>，代表性个体比较自己的各个动作。上式的积分给每个动作加同一个常数，在归一化的指数权重中抵消，所以改进后的动作概率正比于 <span markdown="0">\(\exp(D(x,a)/\tau)\)</span>。这里沿用上文符号，以 <span markdown="0">\(\tau\)</span> 表示论文的熵权重 <span markdown="0">\(\gamma\)</span>。固定群体策略时，个体策略若达到改进算子的不动点，就得到对它的最优回应（命题 4.1）。还要再问一步：所有人采用这一回应，是否恰好执行原先假定的群体策略？命题 4.2 把这个一致性要求与鞅条件放在一起，给出了均衡的验证方法。[第 4.1 节，式 (4.1)–(4.4)](https://arxiv.org/html/2407.04521v3#S4.SS1)

**平均场控制（MFC）允许规划者改变整套规则。** 此时要把同一个 <span markdown="0">\(h\)</span> 同时用于代表性个体和人群，并把个体得分对全体求平均。交换两次积分的顺序，就可以把账重新记到**造成影响的人**名下。对处于 <span markdown="0">\(x\)</span> 的人的动作 <span markdown="0">\(a\)</span>，可以取下面这个 *essential q* 作为分数：

<div class="study-equation">
\[
q_e(x,a)=D(x,a)+\int K(y;x,a)\,\mu(dy).
\]
</div>

注意积分里 <span markdown="0">\(x,y\)</span> 换了位置。原先问「别人这样走，会怎样影响我」；现在问「我这样走，会怎样影响别人」。对任意测试规则 <span markdown="0">\(h\)</span>，按 <span markdown="0">\(\mu(dx)h(da\mid x)\)</span> 平均，两个公式算出的总分相同，这就是式 (4.8) 的积分关系。规划者用 <span markdown="0">\(\exp(q_e(x,a)/\tau)\)</span> 分配动作概率。命题 4.3 证明了在其设定下，精确执行这种改进会使社会价值不下降，若获得不动点，它就是社会最优。命题 4.5 则把这一最优策略与解耦的价值和 q 一起刻画出来。[第 4.2 节，命题 4.3、4.5](https://arxiv.org/html/2407.04521v3#S4.SS2)

### 模拟器不给下一张人群直方图，算法怎样评估策略？

想象每做一次试验，只拿到代表性个体的下一状态和即时奖励。第 5 节的办法是按采样时刻和测试策略的编号分别记账。例如，每一回合都保留时刻 0.5 的位置，用新观测修正该时刻的人群分布估计。这样不会把出发时的人与接近终点的人混在一张直方图里。运行多种测试规则还能让学习者看到，其他人换走法以后，同一个人的处境会怎样变。[算法 1，式 (5.8)、(5.9)](https://arxiv.org/html/2407.04521v3#S5)

<section class="crowd-math-block" aria-labelledby="martingale-result">
<h4 id="martingale-result">定理（原文定理 3.2，固定策略的评估）</h4>
<p>固定个体基准策略 \(\hat\pi\) 和人群基准策略 \(\pi\)。在原文的假设与可容许函数类中，连续候选函数 \(J_d,q_d\) 是这对策略的解耦价值与解耦 q，当且仅当三件事同时成立。第一，\(J_d(T,x,\mu)=g(x,\mu)\)。第二，在每个 \((t,x,\mu)\) 上，人群采用 \(\pi\)、个体从 \(\hat\pi\) 抽取动作时，\(q_d(t,x,\mu,a,\pi)-\tau\log\hat\pi(a\mid t,x,\mu)\) 的动作期望为零。第三，对每个容许测试策略 \(h\)，下列过程是鞅。式中 \(J_s,q_s,r_s\) 均沿测试轨迹计算，\(\beta\) 为折扣率。</p>
<div class="study-equation">
\[
M_s=e^{-\beta s}J_s+\int_t^s e^{-\beta v}(r_v-q_v)\,dv .
\]
</div>
</section>

因此，在今天已知的信息下，这笔修正账的下一次增量应当均值为零。若从拥挤处出发时它总是偏正，候选函数就漏记了与拥挤程度有关的信息。在原文的记号里，熵已进入一致性条件，构造这个鞅时无需再加一次熵奖励。[定理 3.2，式 (3.2)、(3.3)](https://arxiv.org/html/2407.04521v3#S3.SS2)

实际训练用有限组测试策略，把多条轨迹上的增量与由已知信息构造的测试量相乘、取平均，用偏离零的程度更新参数。两类问题共用这一步，但在选取参数化策略时，分别施加上面的均衡条件与社会最优条件。定理 5.5 给出的保证有明确范围：在假设 5.4 下，时间网格变细且测试策略数增多时，离散正交方程的解若有收敛子列，其极限满足连续正交方程。有限次训练做得怎样，还要看独立评估。[第 5 节，定理 5.5](https://arxiv.org/html/2407.04521v3#S5)

### 投资例子里，两个答案为什么恰好重合？

第 6.1 节在财富模型中加入补偿泊松跳跃。若跳幅为 <span markdown="0">\(\Gamma\)</span>，强度为 <span markdown="0">\(\eta\)</span>，每单位仓位的瞬时方差由 <span markdown="0">\(\sigma^2\)</span> 变为 <span markdown="0">\(\sigma^2+\eta\Gamma^2\)</span>。作者求出了显式的高斯策略，两种判据给出的仓位分布完全相同。对照式 (6.2) 前面的 q 公式可以看到原因：涉及人群测试规则的那一项正比于「平均财富减去个人财富」乘以「人群平均仓位」。对同一名投资者，这项不随他单独试的仓位变化；对全体投资者取平均，前一个因子的均值又恰好为零。[第 6.1 节，式 (6.1)、(6.2)](https://arxiv.org/html/2407.04521v3#S6.SS1)

有了解析解，学习误差就有了可核验的标尺。作者另生成 10,000 名个体的测试状态，用同一套输入比较训练各阶段的价值估计与解析值。在报告的主实验中，20,000 回合后，价值的均方根误差从 0.5433 降到 0.007223。这里检验的是价值近似；均衡与社会最优相等已经由公式给出。[第 6.1 节，图 3 与表 2](https://arxiv.org/html/2407.04521v3#S6.SS1)

### 避拥实验里，为什么社会规划者宁可离终点远一点？
{: #crowding}

第 6.2 节里，全体从 <span markdown="0">\((-2,0)\)</span> 出发，目标在 <span markdown="0">\((2,0)\)</span>。**本次独立训练复现了三个指标的排序，也出现了原图里没有的偏差。** 回放到 <span markdown="0">\(t=2\)</span>，MFC 的点云已经明显散开；看到最后一帧，再看深色的中心线，这次 MFC 队伍的中心竟移到了起点左边。原文图 6 中，两支队伍的均值路径都向目标方向移动。这也是为何我们同时展示动画、64 次评估的平均结果和后文的中心位置验算。[对照原文第 6.2 节，图 6 与表 3](https://arxiv.org/html/2407.04521v3#S6.SS2)

{% include mean-field-crowd-replay.html %}

#### 64 次独立评估的结果

下表先在每批 64 人中取平均，再在 64 次独立评估间取平均。每次把相同的随机输入交给两种策略，末列给出配对差及其一个蒙特卡洛标准误。它反映的是给定这两套权重后的评估误差；训练本身只使用了一组种子。

| 本次重训 | MFG | MFC | MFC − MFG（差 ± 标准误） |
|:---|---:|---:|---:|
| 平均终点距离 | 2.83 | 5.21 | +2.38 ± 0.02 |
| 折扣累计拥挤成本 | 214.14 | 135.34 | -78.80 ± 0.60 |
| 折扣累计控制成本 | 11.41 | 33.79 | +22.38 ± 0.08 |

两套策略分别取自 MFG 第 400 回合、MFC 第 1,200 回合的验证检查点。MFC 的确避开了更多沿途拥挤，但原文 MFC 的终点距离为 **2.04**，优于原文无控制的 **4.01**；本次 MFC 的 **5.21** 比本次无控制的 **4.03** 还远。两种策略的群体平均正则化收益之差为 **+0.57 ± 0.85**（MFC 减 MFG，一个配对标准误），这批评估不足以判定哪套已训练策略的总收益更高。

**怎样读回放里的数字。** 设第 <span markdown="0">\(k\)</span> 帧有 <span markdown="0">\(N=64\)</span> 个点。面板的「当前邻近度」对所有有序粒子对的高斯核取平均，保留经验测度中的对角项；「累计拥挤成本」把前面各步的邻近度乘上成本权重和折扣。即使两群人最后站位相同，只要其中一群在早期更挤，累计值就能记下这段差别：

<div class="study-equation">
\[
\widehat F_k=\frac{1}{N^2}\sum_{i,j=1}^{N}k_\ell(X_k^i,X_k^j),
\qquad
\widehat C_{\rm crowd}(n)
=100\Delta t\sum_{k=0}^{n-1} e^{-0.1t_k}\widehat F_k.
\]
</div>

#### 一个点怎样从这一帧走到下一帧？

每隔 <span markdown="0">\(\Delta t=0.05\)</span>，从当前策略抽一次二维速度 <span markdown="0">\(a_k\)</span>。位移还包括个体布朗扰动及偶尔发生的跳跃。给定本步跳了 <span markdown="0">\(n_k\)</span> 次，独立的高斯跳幅之和仍是高斯量，因此原文式 (6.7) 的模拟步可写成

<div class="study-equation">
\[
X_{k+1}=X_k+a_k\Delta t+\sigma\sqrt{\Delta t}\,\xi_k+
\sigma_J\sqrt{n_k}\,\zeta_k,\qquad
n_k\sim{\rm Poisson}(\lambda_J\Delta t).
\]
</div>

两个标准二维高斯向量 <span markdown="0">\(\xi_k,\zeta_k\)</span> 与跳数相互独立。原文取 <span markdown="0">\(\sigma=0.2,\ \lambda_J=0.5,\ \sigma_J=0.1,\ T=5\)</span>。两屏在同一编号粒子和同一时步使用配对随机数，使得路径差异可以追溯到策略与随后的群体分布；不同编号的粒子仍各自经历独立的冲击。

决定动作的成本有两本账。沿途，每单位时间付控制成本 <span markdown="0">\(\tfrac12 |a|^2\)</span> 和拥挤成本 <span markdown="0">\(100 K_\ell(x,\mu)\)</span>，折扣率为 0.1。终点另付 <span markdown="0">\(5|X_T-x_{\rm tar}|^2+0.05|X_T|^2\)</span>，也要折扣。学习的奖励还鼓励随机探索，熵权重为 2。表里的「平均终点距离」用普通距离；优化目标中的终端项用距离的**平方**。即使两群人的中心同样接近目标，队伍更分散的一方仍可能付出更高的终端成本。[原文第 6.2 节与附录 B](https://arxiv.org/html/2407.04521v3#S6.SS2)

<section class="crowd-math-block" aria-labelledby="crowd-variation">
<h4 id="crowd-variation">命题（对称拥挤核的社会边际成本）</h4>
<p>令 \(k_\ell(x,y)=\exp(-|x-y|^2/(2\ell^2))\)，其中 \(\ell=0.8\)，记 \(K_\ell(x,\mu)=\int k_\ell(x,y)\mu(dy)\)。整群人的平均拥挤程度为 \(F(\mu)=\int K_\ell(x,\mu)\mu(dx)\)。若 \(\nu\) 为总质量为零的有限符号测度，并且 \(\mu+\varepsilon\nu\) 沿所考察方向仍为概率测度，则</p>
<div class="study-equation">
\[
\left.\frac{d}{d\varepsilon}F(\mu+\varepsilon\nu)\right|_{0}
=2\int K_\ell(x,\mu)\,\nu(dx).
\]
</div>
<p><strong>证明。</strong> 将两份 \(\mu+\varepsilon\nu\) 代入双重积分。一次项分别来自改变被观察者的位置分布、改变其邻居的位置分布。因 \(k_\ell(x,y)=k_\ell(y,x)\)，交换积分变量后两项相等。剩余项是 \(\varepsilon^2\iint k_\ell(x,y)\nu(dx)\nu(dy)\)，核有界，除以 \(\varepsilon\) 后趋于零。<span aria-label="证毕">□</span></p>
</section>

举个可手算的方向。若把极少量人口从拥挤的 A 移到空旷的 B，取 <span markdown="0">\(\nu=\delta_B-\delta_A\)</span>（A 处有足够质量）。在固定人群下，移动者自身的拥挤变化是 <span markdown="0">\(K_\ell(B,\mu)-K_\ell(A,\mu)\)</span>。规划者还看到了留在 A 或 B 周围的人，其一阶总效果恰好再多一份。这个系数 2 仅属于**当前拥挤项的边际变化**。它说明规划者为什么有更强的疏散动机，走多远、何时收拢还要由控制、终端和熵等成本共同决定。以上命题是根据原文成本直接展开的推导。

**中心已经到达目标，个体还可能离目标很远。** 设某一帧的人群服从以目标为中心的各向同性高斯分布 <span markdown="0">\(\mathcal N(x_{\rm tar},s^2I_2)\)</span>。抽两名独立个体，他们的位置差的每个分量方差是 <span markdown="0">\(2s^2\)</span>。对高斯核积分，再用二维高斯半径的均值，可得

<div class="study-equation">
\[
F(\mu)=\frac{\ell^2}{\ell^2+2s^2},
\qquad
\mathbb E|X-x_{\rm tar}|=s\sqrt{\frac{\pi}{2}}.
\]
</div>

在原文带宽 <span markdown="0">\(\ell=0.8\)</span> 下，让标准差从 0.4 增至 0.8，中心纹丝不动，平均拥挤度就从 **2/3 降到 1/3**，平均目标距离却从 **0.50 增到 1.00**。反过来，若让全体同时向左平移一格，任意两人间的距离都保持原值，拥挤度也完全一样。因而要解释一段实际轨迹，得把「队伍散开」与「队伍走偏」分开。对任意有二阶矩的人群，中心记为 <span markdown="0">\(m_T\)</span>，都可直接展开平方得到

<div class="study-equation">
\[
\mathbb E|X_T-x_{\rm tar}|^2
=|m_T-x_{\rm tar}|^2+
\mathbb E|X_T-m_T|^2.
\]
</div>

第一项衡量全队中心离目标多远，第二项衡量队内分散程度。在本次 64 批评估中，MFG 的两项均值是 **7.48 + 1.27 = 8.75**，MFC 是 **25.74 + 3.86 = 29.60**。两者平均平方距离的差异，约 **88% 来自中心走偏**，其余来自 MFC 队形更分散。队形变松解释了较低的拥挤成本，整队向左偏移本身对疏散没有好处。这个分解针对平方距离；回放面板显示的平均欧氏距离按每个点直接计算。

<section class="crowd-math-block" aria-labelledby="crowd-centroid">
<h4 id="crowd-centroid">推论（本例中社会最优策略的终端中心）</h4>
<p>在第 6.2 节的连续时间 MFC 模型中，动作可取整个平面，扰动均值为零，拥挤核只取决于相对位置。设策略具有有限二阶矩，并允许在状态与动作上作可容许的确定性平移。若存在最优策略，它的人群终端中心必须满足</p>
<div class="study-equation">
\[
m_T^*=\frac{x_0+A w_T x_{\rm tar}}{1+A(w_T+w_R)},
\qquad A=\frac{1-e^{-\beta T}}{c_a\beta}.
\]
</div>
<p><strong>证明。</strong> 对动力学取期望得 \(\dot m_t=\mathbb E[a_t]\)。将位置写成中心与偏差之和，控制写成 \(\dot m_t+(a_t-\dot m_t)\)。两项平方成本取期望后交叉项为零。把群体中心换为任意从 \(x_0\) 出发的可容许确定性曲线，同时平移速度，便可保持中心化的轨迹分布；平移也保持动作密度的熵与每对粒子间的距离。因而中心单独最小化折扣控制成本 \(\int_0^T e^{-\beta t}c_a|\dot m_t|^2dt/2\) 加上终端成本 \(e^{-\beta T}(w_T|m_T-x_{\rm tar}|^2+w_R|m_T|^2)/2\)。</p>
<p>对这个严格凸的变分问题，\(e^{-\beta t}c_a\dot m_t\) 为常向量，终端条件给出 \(c_a\dot m_T=w_Tx_{\rm tar}-(w_T+w_R)m_T\)。积分得 \(m_T-x_0=A c_a\dot m_T\)，代回即得结论。<span aria-label="证毕">□</span></p>
</section>

代入论文参数得到 <span markdown="0">\(m_T^*\approx(1.8825,0)\)</span>。这是从该例结构推出的**中心标尺**，用来检查学习的 MFC 策略有没有把整队带对方向。它并未给出个体应怎样避让，更不能直接决定末期的平均个体距离。

#### 原文表 3 观察到了什么？

{% include mean-field-crowd-results.html %}

读图可以先只看终点：MFG 学到的策略平均比 MFC **更接近目标 0.50**。再看沿途：MFC **多付 6.89 的控制成本，少付 17.02 的拥挤成本**。在这组参数下，规划者有理由多花力气疏散人群，哪怕队伍最后离目标稍远。两列是各自学到的策略在 64 次独立评估中的平均结果。论文还试了有限组策略扰动，MFG 一列的相对改进为 0.00%；这个数字只说明所测扰动没有带来可见收益。与投资例子里的解析等式相比，这里的分歧是数值观察。[表 3 与图 4–6](https://arxiv.org/html/2407.04521v3#S6.SS2)

#### 两屏中的动作是怎样学出来的？

附录 B 给了训练这个例子的一种具体方法。网络读取当前位置、时间、群体均值和方差，还能看到当地的核密度及其梯度。设 <span markdown="0">\(P\)</span> 为网络生成的正定精度矩阵，<span markdown="0">\(\nu\)</span> 为个体动作的一次项系数，<span markdown="0">\(C^\top\bar u\)</span> 为群体影响的一次项系数（<span markdown="0">\(\bar u\)</span> 是学习到的群体特征均值）。把动作打分除以熵权重后，和动作有关的部分都可以配方：

<div class="study-equation">
\[
\begin{aligned}
b^\top a-\tfrac12 a^\top Pa
&=-\tfrac12(a-P^{-1}b)^\top P(a-P^{-1}b)
  +\tfrac12 b^\top P^{-1}b,\\
a\mid(t,x,\mu)&\sim\mathcal N(P^{-1}b,P^{-1}).
\end{aligned}
\]
</div>

MFG 用 <span markdown="0">\(b=\nu\)</span>；MFC 用 <span markdown="0">\(b=\nu+C^\top\bar u\)</span>。这就是前文「把对别人的影响记回动作上」在动画里的落点。两套网络独立训练，所以它们学到的精度矩阵和动作幅度也可以不同。[附录 B.2，式 (B.2)、(B.3)](https://arxiv.org/html/2407.04521v3#A2.SS2)

本次按附录重写了模拟器和训练程序。每组用 64 个经验粒子、20 套扰动策略，跑 5,000 回合；价值与 q 网络各有两层 64 单元的隐藏层，群体项的秩为 16。训练量除以 1,000，熵权重在这个尺度上是 0.002。每 50 回合用 32 次验证模拟比较各次保存的策略，各组选验证正则化收益最高者。再用独立于训练和验证的 64 次模拟评估，并把第一组评估中的 64 条粒子轨迹用于动画。作者未随 arXiv 源文件提供权重或随机种子，本次采用自行设定的种子和初始化。[原文附录 B.1–B.4](https://arxiv.org/html/2407.04521v3#A2)

**一个能独立验算的基准。** 把动作全部设为零，每个坐标的终端方差就是 <span markdown="0">\(T(\sigma^2+\lambda_J\sigma_J^2)=0.225\)</span>。起点距目标为 4，二维平均平方距离应为 <span markdown="0">\(4^2+2\times0.225=16.45\)</span>，折扣终端目标成本为 <span markdown="0">\(5e^{-0.5}\times16.45\approx49.89\)</span>。本次 64 批人群的模拟估计为 **49.96**。这个检查独立于学习算法，可用来核对跳跃方差、距离平方和终端折扣。

要重放同一批人，可下载复现包，按其中 README 安装依赖，在解压目录执行 <code>python reproduce.py export --work checkpoints --out output</code>。包内保留两套已训练权重、验证记录和每次评估的结果，README 也列出了从头训练的命令。[下载代码、权重和评估数据](/files/mean-field-crowd-reproduction/reproduction.zip) · [查看统计量与随机种子](/files/mean-field-crowd-reproduction/metrics.json)

## 如果行动还能改变整个群体对共同冲击的暴露呢？

第二篇的小艇模型中，共同噪声强度由环境指定。Zhenjie Ren、Xiaoli Wei、Xiang Yu 与 Xun Yu Zhou 的两篇 2026 年预印本进一步允许控制进入共同噪声系数。设想一群投资者都面对同一次市场波动，改变全体仓位也会改变群体财富分布对这次波动的反应。数学上，条件分布的随机波动给 HJB 方程带来一个关于整套策略的非线性项。于是前面逐个状态直接代入指数公式的做法，在一般情形下需要重新推导。[理论篇，第 3、4 节](https://arxiv.org/html/2604.27372v1)

理论篇在相应凹性等条件下用双层不动点刻画最优策略。给定旧策略，做一次改进本身就要解一个内层不动点。改进后不再变化，才满足外层的最优条件。算法篇用离散时刻实际抽取的动作产生数据，量化它们替代理想松弛模型数据时的误差，再用鞅正交条件估计价值和 q、用内层迭代更新策略。文中对内层迭代的收敛证明针对无限时域 LQ 情形。[Ren 等，算法篇](https://arxiv.org/abs/2604.27378) · [站内笔记：逐步抽样和松弛控制](/blog/mixed-policies-relaxed-controls/)

现在回看最后一分钟的试验：一张真实轨迹给出一次盈亏，多次试验才有机会估计规则对平均收益和风险的影响。讲义先确定该记录哪张人群分布、该试哪套规则；连续时间 q-learning 再利用短暂试行的价值变化来评估并改进规则。[重看第一篇的 11 格分流](/blog/mean-field-reinforcement-learning/)
