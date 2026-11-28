---
title: "把动作换成分布以后，还是原来的控制问题吗？"
date: 2026-11-27
lang: zh-CN
permalink: /blog/randomized-policies-entropy/
categories: [blog]
reading_pdf: /files/randomized-policies-entropy/reading-notes.pdf
animation_anchor: mv-temperature
excerpt: "从短时矩和鞅问题推导探索动力学，用两个可手算的例子分清同分布、同最优值和零温极限，再看熵在投资模拟与美股回测里究竟改变了什么。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

Wang 与 Zhou（2020 MF）在连续时间均值–方差投资问题中算出了探索的代价。假设投资者知道市场参数，仍按最优探索策略随机选择仓位。若用原来的均值–方差目标评价，这样做比采用经典最优仓位多出 **<span markdown="0">\(\lambda T/2\)</span>** 的期望二次损失，其中 <span markdown="0">\(\lambda\)</span> 是探索温度，<span markdown="0">\(T\)</span> 是投资期限。同一篇论文也考察了参数未知时的学习：在作者的一组模拟中，随训练回合逐渐降温，比始终保持初始温度得到更高的夏普比率。如果探索会牺牲已知模型里的最优表现，那么在还要从数据中学习仓位时，该怎样安排探索？[Wang 与 Zhou，*Mathematical Finance*，定理 3.4 与图 5](https://doi.org/10.1111/mafi.12281)

上一篇讨论了 Carmona 与 Laurière（2026 SIAM Review）提出的问题：**给定**一枚依状态而变的“硬币”，每隔一小段时间抛一次，会生成什么轨迹？这一篇再问，如果连硬币的正反面概率也交给控制者选择，哪条规则会胜出？答案取决于动作怎样进入状态方程，也取决于评分时是否给探索本身加分。[Carmona 与 Laurière 原文](https://doi.org/10.1137/25M1782856) · [上一篇《每一步都抽一个动作，能走出连续时间的松弛轨迹吗？》](/blog/mixed-policies-relaxed-controls/)

[观看均值–方差投资动画](#mv-temperature) · [下载全文 PDF（含动画关键帧）](/files/randomized-policies-entropy/reading-notes.pdf)

[短时矩](#moments) · [边际分布与投影定理](#mimicking) · [鞅问题与网格执行](#martingale) · [等价性的层次](#equivalence) · [熵怎样进入目标](#entropy) · [香农熵与 KL](#shannon-kl) · [停时与切换](#dong-stopping-switching) · [数值与实证](#evidence)

## 1. 从短时矩出发，为什么要平均方差？
{: #moments}

设状态是一维的。严格控制在时刻 <span markdown="0">\(t\)</span> 选定一个动作 <span markdown="0">\(a\)</span>，短时间内，状态的平均变化率是 <span markdown="0">\(b\)</span>，受布朗冲击的系数是 <span markdown="0">\(\sigma\)</span>，单位时间奖励是 <span markdown="0">\(r\)</span>。随机反馈策略则在看到状态 <span markdown="0">\(x\)</span> 后给出动作分布 <span markdown="0">\(\pi(da\mid t,x)\)</span>。在计算机上执行时，先按这个分布抽一个动作，再接收这一小段的环境噪声。把时刻和状态暂时固定，记 <span markdown="0">\(\pi\)</span> 为此处的动作分布，步长为 <span markdown="0">\(h\)</span>。冻结系数的一步 Euler 更新为

<div class="study-equation">
\[
\Delta X=b(a)h+\sigma(a)\sqrt h\,Z,\qquad
a\sim\pi,\quad Z\sim\mathcal N(0,1),\quad a\perp Z .
\]
</div>

在同一状态重做许多次这样的试验，会估出两个不同的平均数。增量的均值除以 <span markdown="0">\(h\)</span> 给出平均漂移。增量的平方除以 <span markdown="0">\(h\)</span> 后取平均，主项是平均局部方差。假设 <span markdown="0">\(b\)</span> 和 <span markdown="0">\(\sigma\)</span> 在动作分布下的二阶矩有限，上面这一步可以直接算：

<div class="study-equation">
\[
\frac{\mathbb E[\Delta X]}{h}=\int b(a)\,\pi(da),\qquad
\frac{\mathbb E[(\Delta X)^2]}{h}
=\int \sigma(a)^2\,\pi(da)+h\int b(a)^2\,\pi(da).
\]
</div>

当 <span markdown="0">\(h\)</span> 趋于零时，用这两个局部特征定义**松弛状态**。松弛控制把每个时刻的控制量扩大为动作上的概率测度，并要求它只使用当时可用的信息。本文取马尔可夫反馈形式，在每个时刻沿当前状态取策略分布，得到下面的一维扩散表示，<span markdown="0">\(B\)</span> 为该表示中的布朗运动：

<div class="study-equation">
\[
\begin{aligned}
dX_t^\pi&=\bar b(t,X_t^\pi)\,dt+\sqrt{\bar c(t,X_t^\pi)}\,dB_t,\\
\bar b(t,x)&=\int_A b(t,x,a)\,\pi(da\mid t,x),\\
\bar c(t,x)&=\int_A \sigma(t,x,a)^2\,\pi(da\mid t,x).
\end{aligned}
\]
</div>

多维状态中，需平均的是协方差矩阵 <span markdown="0">\(\sigma\sigma^\top\)</span>。看一个最简单的头寸就知道顺序为什么重要。等概率做多一股、做空一股，市场冲击的系数分别是 <span markdown="0">\(+1\)</span> 和 <span markdown="0">\(-1\)</span>。平均头寸是 0，每次实际持仓的方差率却都是 1。若先平均头寸再平方，就会把全部风险算掉。

**探索动力学最初是怎样推导的？** Wang、Zariphopoulou 与 Zhou（2020 JMLR）在 §2.1 考察独立重复的控制试验，用大数律和增量的一、二阶矩引出探索动力学。上面冻结同一状态的一步计算便于看清其中的系数。原文 §3 随后用动态规划和 Hamilton–Jacobi–Bellman（HJB）方程求最优分布，Wang 与 Zhou 的均值–方差论文也沿用这一思路。HJB 里的“对分布取最大值”和 Pontryagin 随机最大值原理是两种不同的论证。Bo、Huang 与 Jingfei Wang（2026 arXiv 预印本）给出了后者用于 RL 的一个例子：他们从伴随倒向随机微分方程得到 Hamiltonian 梯度，再用轨迹数据更新参数化策略。[Wang、Zariphopoulou 与 Zhou，§§2–3](https://www.jmlr.org/papers/v21/19-144.html) · [Wang 与 Zhou，§§2–3](https://doi.org/10.1111/mafi.12281) · [Bo、Huang 与 Wang，§3](https://arxiv.org/abs/2609.38745)

### 从短时矩到边际分布，中间还需要哪一步？
{: #mimicking}

Brunick 与 Shreve（2013 AAP）在 *Mimicking an Itô Process by a Solution of a Stochastic Differential Equation* 中从一个**已经定义好的 Itô 过程**出发。设其瞬时漂移为 <span markdown="0">\(\beta_t\)</span>、扩散系数为 <span markdown="0">\(\Sigma_t\)</span>，两者都可以依赖过去的信息。推论 3.7 给出一种只看当前时刻和状态的系数选择。对几乎处处的时刻，取下列条件期望的可测版本：

<div class="study-equation">
\[
\begin{aligned}
\widehat b(t,x)&=\mathbb E[\beta_t\mid X_t=x],\\
\widehat\sigma(t,x)\widehat\sigma(t,x)^\top
&=\mathbb E[\Sigma_t\Sigma_t^\top\mid X_t=x].
\end{aligned}
\]
</div>

若在每个有限时段上，漂移的范数和协方差的范数对时间与概率可积，则以这组系数构造的 SDE **存在一个弱解**，使得在**每个固定时刻**，新状态与原状态同分布。放回控制问题，若原过程的系数为 <span markdown="0">\(b(t,X_t,a_t)\)</span> 和 <span markdown="0">\(\sigma(t,X_t,a_t)\)</span>，且给定 <span markdown="0">\(X_t=x\)</span> 时动作的条件分布正是 <span markdown="0">\(\pi(da\mid t,x)\)</span>，这两个条件期望就化为上节对策略的积分。因此，到期只依赖 <span markdown="0">\(X_T\)</span> 的可积支付，在两个模型里有相同的期望。若支付还取决于价格中途是否触及某一水平，各时刻单独的分布就不够了。作者在推论 3.10 中把历史最高价也纳入状态，进而匹配给定时刻价格与历史最高价的联合分布。要识别整条路径的分布，还需要额外条件。[Brunick 与 Shreve，*The Annals of Applied Probability* 23(4)，1584–1628](https://doi.org/10.1214/12-AAP881) · [原文第 1592 页，推论 3.7](https://www.math.cmu.edu/users/shreve/MimickingItoProcess.pdf#page=9)

这篇论文与连续时间 RL 有直接的引用关系。Jia 与 Zhou（2023 JMLR）在 *q-Learning in Continuous Time* 第 8 页讨论式 (8)–(9) 时，明确引用了 Brunick 与 Shreve 的定理 3.6。对固定策略，先把运行奖励按给定状态下的动作分布取平均，再利用各时刻状态的边际分布，就能比较可积的期望累计奖励与终端奖励。这一步的前提是抽样后的状态已经构成合法的 Itô 过程。Jia 与 Zhou（2025 JMLR 勘误）随后指出，若在连续时间的每个时刻都独立抽取新动作，所得动作过程未必具有定义随机积分所需的渐进可测性。勘误从探索方程定义策略价值，在实施时改用网格抽样、区间内保持动作。这也解释了为什么有了投影定理，仍要研究策略怎样执行。[Jia 与 Zhou 原文，第 8 页](https://www.jmlr.org/papers/volume24/22-0755/22-0755.pdf#page=8) · [JMLR 勘误，§§1.1–1.2](https://www.jmlr.org/papers/volume24/22-0755/erratum.pdf)

## 2. 从鞅问题出发，怎样认出同一个状态模型？
{: #martingale}

另一条路先问：**观察状态的任意一个光滑函数，能预报的短时变化是多少？** 例如观察持仓损益本身，看到的是漂移。观察损益的平方，还会看到波动的贡献。对于一个固定动作 <span markdown="0">\(a\)</span> 和一个光滑测试函数 <span markdown="0">\(\varphi\)</span>，Itô 公式给出变化率，也就是这个动作的生成元。按策略平均这个算子，得到

<div class="study-equation">
\[
\mathcal L_t^a\varphi(x)
=b(t,x,a)\varphi'(x)+\tfrac12\sigma(t,x,a)^2\varphi''(x),
\qquad
\mathcal L_t^\pi\varphi(x)
=\int_A\mathcal L_t^a\varphi(x)\,\pi(da\mid t,x).
\]
</div>

给定初值，对每个光滑紧支撑的 <span markdown="0">\(\varphi\)</span>，要求下面的过程是鞅：

<div class="study-equation">
\[
M_t^\varphi=\varphi(X_t)-\varphi(X_0)
-\int_0^t \mathcal L_s^\pi\varphi(X_s)\,ds .
\]
</div>

意思是，把截至此刻可预报的变化扣掉，剩下的增量在给定过去后均值为零。**这组要求就是鞅问题。** 上节的松弛扩散由 Itô 公式满足它。若另一个候选状态也满足同一组要求，并且这个鞅问题在给定初值下依分布唯一，两种构造就给出同一状态分布。这个推导甚至不必先指定两种表示共用哪一条布朗路径。

Bo、Huang、Yu 与 Zhang（2026 MFE）的跳扩散论文有一个值得留意的版本差异。**预印本（2024 arXiv v2）** 在 §2.1 式 (2.6)–(2.10) 写出了受控鞅问题。对有跳的状态，每个动作决定一种跳后位置，生成元要平均的是测试函数在跳前、跳后的差。例如向上和向下各跳一格，观察平方时都会留下痕迹，把跳幅先平均成零会丢掉这一项。**期刊版** 转而明确构造网格采样，在相邻决策时刻之间保持动作。定理 2.4 在其光滑性等假设下证明，对于固定策略和足够光滑的测试函数，单时刻观测的期望误差随网格步长按一阶衰减，并且对观测时刻一致。该文 §3 另外用鞅条件刻画价值和 <span markdown="0">\(q\)</span> 函数，那里要识别的对象已经换了。[arXiv v2，§2.1](https://arxiv.org/pdf/2407.03888v2) · [*Mathematics and Financial Economics* 期刊版，§§2–3](https://doi.org/10.1007/s11579-026-00419-4)

这也说明了 Carmona 与 Laurière 那篇 *SIAM Review* 在哪里派得上用场。普通的连续时间可测框架中，不能直接照搬“每个实数时刻都独立抽一个新动作”。作者在 §4 讨论这一障碍，在定理 5.2 中则真正从可执行的网格策略出发。当动作只控制漂移且满足其正则条件时，共用市场噪声的两条轨迹，在网格点上的最大偏差的均方根为 <span markdown="0">\(O(\sqrt h)\)</span>。命题 5.5 给出动作控制波动时同噪声强误差不消失的反例。文中固定了策略，§6 的模拟检验执行误差；关于熵能否改善学习，需要另找证据。[Carmona 与 Laurière，§§4–6](https://epubs.siam.org/doi/10.1137/25M1782856)

## 3. 说两个模型“等价”时，比较的是什么？
{: #equivalence}

| 比较对象 | 可以得到的结论 |
|---|---|
| 原 Itô 过程与按当前状态投影所得的弱解 | Brunick–Shreve 定理给出每个固定时刻相同的边际分布。跨时刻的联合分布需要另外考察。 |
| 同一固定策略的两种状态表示 | 初值相同、满足同一个适定鞅问题，则状态过程同分布。逐路径相等还取决于怎样耦合噪声。 |
| 严格控制与**无熵**松弛控制的最优值 | 在允许快速切换的控制类、动力学稳定且成本可逼近等条件下，两者同值。最优解是否能在严格控制中取到，要另查。 |
| **正温度**探索问题与原问题 | 奖励已随动作分布改变，按原目标评价可能有损失。某些模型能证明温度趋零时最优值收敛、策略向经典动作集中。 |

无熵情形下的最优值可以自己验算。设一个装置只有向左、向右两档速度，均为每秒一单位。从原点出发，希望在一秒钟内尽量贴着原点，成本为位置平方的时间积分。若各给两档一半权重，平均速度为零，松弛轨迹一直在原点，成本恰为零。严格控制若要达到这个成本，连续的位置轨迹就得处处为零，可它的速度在几乎处处只能取 <span markdown="0">\(\pm 1\)</span>。

严格控制仍能把成本做到任意小。把一秒均分成 <span markdown="0">\(n\)</span> 段，每段先向右走半段，再向左走半段。每个来回的最高位置是 <span markdown="0">\(1/(2n)\)</span>，总成本为

<div class="study-equation">
\[
n\cdot 2\int_0^{1/(2n)}s^2\,ds=\frac{1}{12n^2}\longrightarrow 0.
\]
</div>

于是严格问题的**下确界**和松弛问题的**最小值**都是零。Bahlali、Mezerdi 与 Djehiche（2006 JAMSA）给出了受控扩散情形的逼近结果。每个严格动作都能嵌入为单点分布 <span markdown="0">\(\delta_a\)</span>。反过来，在论文的条件下，可以构造快速切换的严格控制，使状态和原目标的期望成本逼近松弛控制。这一步叫颤振逼近（chattering）。如果装置规定一秒只能换一次档，例子里的逼近序列就已超出可行范围。[Bahlali、Mezerdi 与 Djehiche，*Journal of Applied Mathematics and Stochastic Analysis*，定理 3.1 和推论 3.2](https://doi.org/10.1155/JAMSA/2006/72762)

## 4. 熵怎样进入目标，又怎样选出高斯策略？
{: #entropy}

到这里，我们只允许控制者**选择一个分布**。要让控制者愿意给暂时较差的动作留出概率，还要写明这样做能获得多少额外奖励。设 <span markdown="0">\(\lambda>0\)</span> 为温度，<span markdown="0">\(g\)</span> 为终端奖励，<span markdown="0">\(\pi_s\)</span> 表示在时刻 <span markdown="0">\(s\)</span> 的状态下采用的动作分布。在有限期限的奖励最大化问题中，可把目标写成

<div class="study-equation">
\[
J_\lambda(\pi)=\mathbb E\!\left[
g(X_T^\pi)+
\int_0^T\left\{
\int_A r(s,X_s^\pi,a)\,\pi_s(da)+\lambda\,\mathcal H(\pi_s)
\right\}ds\right].
\]
</div>

这里的熵是**每单位时间**的奖励。若每隔 <span markdown="0">\(h\)</span> 决策一次，近似这一积分时，每步熵奖励也要乘 <span markdown="0">\(h\)</span>。有限动作上的 Shannon 熵为 <span markdown="0">\(-\sum_i p_i\log p_i\)</span>。只有两个动作时，若它们各给 1 分、0 分，且不影响未来，给高分动作的概率为 <span markdown="0">\(p\)</span>，无熵目标就等于 <span markdown="0">\(p\)</span>。加入熵后，最优概率可以手算：

<div class="study-equation">
\[
\max_{0\le p\le1}\Big\{p-\lambda[p\log p+(1-p)\log(1-p)]\Big\},
\qquad p_\lambda=\frac{1}{1+\exp(-1/\lambda)} .
\]
</div>

取 <span markdown="0">\(\lambda=1/\log 3\)</span>，最优策略恰好 **四次里平均三次选高分动作**，按原规则计分只能拿到 0.75 分。若动作的真实得分还要靠数据估计，留给另一个动作的 0.25 概率也意味着能继续观察它的表现。等到两个得分都已知道，原规则的最优选择当然是每次都拿 1 分。这个例子把“有机会学到东西”和“当下多拿原始奖励”分得很清楚。

### 香农熵和 KL 散度之间差了什么？
{: #shannon-kl}

设 <span markdown="0">\(p_i\)</span> 是策略选择动作 <span markdown="0">\(i\)</span> 的概率，<span markdown="0">\(q_i\)</span> 是参考策略给这个动作的概率。香农熵 <span markdown="0">\(\mathcal H(p)\)</span> 只看实际策略有多分散。KL 散度（相对熵）再问一步：动作按 <span markdown="0">\(p\)</span> 产生，如果用 <span markdown="0">\(q\)</span> 给它们分配概率，平均要多承受多少对数损失？用自然对数，两者通过交叉熵联系起来。[Cover 与 Thomas（2006 Wiley），*Elements of Information Theory* 第 2 章](https://doi.org/10.1002/047174882X.ch2)

<div class="study-equation">
\[
\begin{aligned}
\mathcal H(p)&=-\sum_i p_i\log p_i, &
\mathcal H(p,q)&=-\sum_i p_i\log q_i,\\
D_{\mathrm{KL}}(p\Vert q)
&=\sum_i p_i\log\frac{p_i}{q_i}
=\mathcal H(p,q)-\mathcal H(p).
\end{aligned}
\]
</div>

平均用的是 <span markdown="0">\(p\)</span> 的权重，所以交换两个分布一般会改变答案。若 <span markdown="0">\(p_i>0\)</span> 而 <span markdown="0">\(q_i=0\)</span>，散度为正无穷。若 <span markdown="0">\(q\)</span> 是 <span markdown="0">\(K\)</span> 个动作上的均匀分布 <span markdown="0">\(U_K\)</span>，每个动作的对数损失都是 <span markdown="0">\(\log K\)</span>，于是

<div class="study-equation">
\[
D_{\mathrm{KL}}(p\Vert U_K)=\log K-\mathcal H(p).
\]
</div>

这解释了为什么在固定动作集、固定期限的模型里，**奖励香农熵**和**惩罚相对于均匀策略的 KL**会选出同一个策略。若参考策略有偏好，它就会影响最优动作。仍用刚才两动作相差 1 分的例子，温度仍取 <span markdown="0">\(\lambda=1/\log 3\)</span>。惩罚 <span markdown="0">\(D_{\mathrm{KL}}(p\Vert q)\)</span> 时，最优策略选高分和低分动作的概率之比，是参考概率之比乘以 <span markdown="0">\(e^{1/\lambda}=3\)</span>。参考概率各半时，高分动作占 <span markdown="0">\(3/4\)</span>。若参考策略原先只给高分动作 <span markdown="0">\(1/4\)</span> 的概率，更新后两个动作恰好各半。

<figure>
  <a href="/files/randomized-policies-entropy/entropy-policy.png"><img src="/files/randomized-policies-entropy/entropy-policy.png" alt="两种参考策略下，高分动作的最优概率随温度升高而下降。在温度 1/log 3 处，两条曲线分别为 0.75 和 0.50。" loading="lazy"></a>
  <figcaption>图 1　两个动作的得分相差 1。低温时策略倾向于高分动作。升温后，选择概率逐渐接近各自的参考概率。图中标出了正文里可以手算的两个点。</figcaption>
</figure>

在连续动作空间上，还要交代**密度相对于什么测度**。取参考测度 <span markdown="0">\(m\)</span>，密度为 <span markdown="0">\(p=d\pi/dm\)</span>，令熵为 <span markdown="0">\(-\int p\log p\,dm\)</span>。取 Lebesgue 测度得到微分熵，它依赖动作的计量单位。在整个实数轴上也没有均匀概率分布可作参照。若 <span markdown="0">\(m\)</span> 本身是参考概率分布，同一个积分给出负的相对熵 <span markdown="0">\(-D_{\mathrm{KL}}(\pi\Vert m)\)</span>。连续动作上的单点分布没有 Lebesgue 密度，所以讨论恢复严格动作时，要用分布的弱极限。

具体求解时，一个动作的得分包括眼前奖励和它对未来价值的瞬时影响。设价值函数足够光滑。无熵时，用经典价值函数算出动作得分，分布只要集中在取得最高分的动作上，就能达到局部最大值。若有几个动作并列第一，也允许在它们之间随机选择。带上述熵时，用正则化价值函数 <span markdown="0">\(V_\lambda\)</span> 计算得分，即 <span markdown="0">\(H(a)=r(t,x,a)+\mathcal L_t^a V_\lambda(t,x)\)</span>。设归一化常数有限且为正，各项积分有定义且下式给出的策略可容许，HJB 中对分布的优化就变为

<div class="study-equation">
\[
\begin{aligned}
Z_\lambda&=\int_A e^{H(a)/\lambda}\,m(da),&
\pi_\lambda^*(da)&=\frac{e^{H(a)/\lambda}}{Z_\lambda}\,m(da),\\
\sup_\pi\Big\{\int_A H\,d\pi+\lambda\mathcal H(\pi)\Big\}
&=\lambda\log Z_\lambda .
\end{aligned}
\]
</div>

证明只用一行代换。用右边的最优密度改写目标，任意容许密度的得分都等于 <span markdown="0">\(\lambda\log Z_\lambda-\lambda D_{\mathrm{KL}}(\pi\Vert\pi_\lambda^*)\)</span>。相对熵非负，两分布相同时为零，于是得到上式的 Gibbs 分布。相应的有限期限 HJB 方程为 <span markdown="0">\(\partial_t V_\lambda+\lambda\log Z_\lambda=0\)</span>，终端条件是 <span markdown="0">\(V_\lambda(T,x)=g(x)\)</span>。特别地，动作可取整个实数轴，以 Lebesgue 测度为参考，若对常数 <span markdown="0">\(C\)</span> 有 <span markdown="0">\(H(a)=C-\kappa(a-m_0)^2/2\)</span> 且 <span markdown="0">\(\kappa>0\)</span>，则策略恰为**均值 <span markdown="0">\(m_0\)</span>、方差 <span markdown="0">\(\lambda/\kappa\)</span> 的高斯分布**。同一温度下，动作选错一点损失就很大的方向，探索范围自然更窄。[Wang、Zariphopoulou 与 Zhou，§§3–4](https://www.jmlr.org/papers/v21/19-144.html)

换一种熵，策略形状也会变。例如对 Lebesgue 密度采用二阶 Tsallis 熵 <span markdown="0">\(1-\int p(a)^2\,da\)</span>，局部优化的一阶条件和非负约束给出 <span markdown="0">\(p(a)=[H(a)-c]_+/(2\lambda)\)</span>，其中 <span markdown="0">\([\,\cdot\,]_+\)</span> 取正部，常数 <span markdown="0">\(c\)</span> 使总概率为 1。同一个向下开的二次得分，此时产生一段有限区间上的抛物线密度，区间以外的动作概率为零。Bo 等人的跳扩散工作正是利用这类带截断的密度构造探索策略。[Bo 等，§2 与投资清算例](https://arxiv.org/html/2407.03888v4)

还有一种做法把相对熵放进**训练时的策略更新**。Szpruch、Treetanthiploet 与 Zhang（2024 SICON）在同一个线性二次学习问题里比较了两种选择。一种在运行成本中惩罚策略偏离固定参考分布，另一种每回合把**上一轮策略**当作参考，限制这一次更新走多远。因此，读到一句“算法用了 KL”时，先找它的参照分布，再看该项是否进入最终评价策略的目标，就能读出它在做什么。[Szpruch、Treetanthiploet 与 Zhang，*SIAM Journal on Control and Optimization*，算法 1、2](https://doi.org/10.1137/22M1515744)

### 随机停时和最优切换中的 KL 在比较什么？
{: #dong-stopping-switching}

**最优停时。** Dong（2024 SICON）研究美式期权的随机行权。只要尚未行权，投资者就可以选一个停止强度 <span markdown="0">\(a\ge 0\)</span>。在很短的时间 <span markdown="0">\(h\)</span> 内，停止概率约为 <span markdown="0">\(ah\)</span>。对“停止、继续”这两个结果的香农熵作展开，可得

<div class="study-equation">
\[
\mathcal H_{\rm bin}(ah)
=-ah\log h+h\underbrace{(a-a\log a)}_{R(a)}+o(h).
\]
</div>

论文取展开中的有限系数 <span markdown="0">\(R(a)\)</span> 作为每单位存续时间的探索奖励，并指出 <span markdown="0">\(1-R(a)=a\log a-a+1\)</span>。后一式有直接的概率解释：把强度为 <span markdown="0">\(a\)</span> 的停止决策与**单位强度**的参考决策相比，短时 KL 除以步长的极限就是它。更一般地，对 <span markdown="0">\(q_0>0\)</span>，固定两个强度后有

<div class="study-equation">
\[
\lim_{h\downarrow0}
\frac{D_{\mathrm{KL}}\!\left(\operatorname{Bern}(ah)\,\Vert\,\operatorname{Bern}(q_0h)\right)}{h}
=\underbrace{a\log(a/q_0)-a+q_0}_{d(a\Vert q_0)} .
\]
</div>

这里 <span markdown="0">\(\operatorname{Bern}(p)\)</span> 表示成功概率为 <span markdown="0">\(p\)</span> 的伯努利分布，约定 <span markdown="0">\(0\log 0=0\)</span>。读原文式 (2.1) 时，值得留意存续权重：只有尚未行权才获得 <span markdown="0">\(\lambda R(a)\)</span>，而何时行权取决于策略。因此，把 <span markdown="0">\(R(a)=1-d(a\Vert1)\)</span> 代回总目标后，那个 1 的累计贡献也随策略而变。[Dong，*SIAM Journal on Control and Optimization*，§§2.1–2.2](https://doi.org/10.1137/22M1516725)

**最优切换。** Dong（2026 arXiv 预印本）允许反复切换模式，同时选择**何时跳、跳向哪里**。在当前模式 <span markdown="0">\(i\)</span>，<span markdown="0">\(q_{ij}\)</span> 是跳向模式 <span markdown="0">\(j\)</span> 的强度，参考链给每条可行的边单位强度。作者将每一条边的 <span markdown="0">\(d(q_{ij}\Vert1)\)</span> 相加，沿受控过程累计并取期望。在论文规定的观察期限内（离开区域与独立指数时钟到期，两者取早），这个量恰是受控路径律相对于参考路径律的 KL 散度。原来的成本中加上的是 <span markdown="0">\(\lambda D_{\mathrm{KL}}(\mathbb P^q\Vert\mathbb P^0)\)</span>。[Dong，*Randomized Optimal Switching Problem and Related Mirror Descent Flow*，§2.2](https://arxiv.org/html/2606.12875v1#S2.SS2)

可以用前面的香农熵恒等式拆开这个惩罚。若有 <span markdown="0">\(K\)</span> 个可选目的地，记总跳率 <span markdown="0">\(s=\sum_{j\ne i}q_{ij}>0\)</span>，给定发生跳转后的目的地概率 <span markdown="0">\(p_j=q_{ij}/s\)</span>。直接展开对数得到

<div class="study-equation">
\[
\sum_{j\ne i}d(q_{ij}\Vert1)
=d(s\Vert K)+s\,[\log K-\mathcal H(p)] .
\]
</div>

第一项衡量总跳率偏离参考值多少，第二项衡量各目的地的选择概率偏离均匀分布多少。只有两个模式时，从当前模式出发只有一个目的地。此时目的地的香农熵为零，切换强度从参考值 1 提高到 2，仍会产生每单位时间 <span markdown="0">\(2\log 2-1\)</span> 的 KL 代价。原因很直观：两条链每次都跳到同一个地方，但一条平均等一个时间单位，另一条在保持该强度时平均只等半个时间单位。

<figure>
  <a href="/files/randomized-policies-entropy/switching-kl.png"><img src="/files/randomized-policies-entropy/switching-kl.png" alt="三模式切换中，固定总跳率时，两个目的地各占一半使惩罚最小；固定目的地概率相等时，总跳率为 2 使惩罚最小。" loading="lazy"></a>
  <figcaption>图 2　三模式模型中，每个模式有两个可选目的地，参考强度各为 1。分别固定总跳率和目的地概率，就能单独看到两种偏离对 KL 代价的贡献。</figcaption>
</figure>

## 5. 熵的效果，到底用什么来量？
{: #evidence}

**知道真模型时，可以精确计算试错的代价。** Wang 与 Zhou 的单风险资产、有限期限均值–方差模型允许把股票投资额取为实数。固定正温度时，高斯策略的均值等于经典最优反馈在同一时刻、状态给出的投资额，实际抽出的投资额有额外方差。按**去掉熵的原二次损失**评价最优探索策略，和经典最优策略相比，期初的期望损失恰好多出 <span markdown="0">\(\lambda T/2\)</span>。定理 3.3 进一步给出零温度极限：每个时刻和状态下，高斯策略弱收敛至经典投资额的单点分布，正则化值也收敛到经典值。这里同时出现了同一个反馈中心、不同的正温表现，以及相同的极限值。[Wang 与 Zhou，定理 3.1–3.4](https://doi.org/10.1111/mafi.12281)

### 同一个财富目标，三种探索温度
{: #mv-temperature}

假设今天的贴现财富是 1，希望一年后的**平均贴现财富**达到 1.05。把探索温度从 <span markdown="0">\(0.01\)</span> 调高到 <span markdown="0">\(0.04\)</span>，投资者是想在股票里多放一些钱，还是愿意在同一个中心附近尝试更分散的仓位？先看动画里的仓位横轴，再看财富随时间展开。

<figure>
  <video controls playsinline preload="metadata" width="1280" height="720" style="display:block;width:100%;height:auto;border-radius:6px" poster="/files/randomized-policies-entropy/mv-temperature-poster.jpg" aria-label="比较三档探索温度下，同一状态的风险资产持仓分布、共享噪声的贴现财富样本轨迹和理论终端方差">
    <source src="/files/randomized-policies-entropy/mv-temperature.mp4" type="video/mp4">
    <a href="/files/randomized-policies-entropy/mv-temperature.mp4">打开均值–方差投资动画</a>
  </video>
  <figcaption>中文无声动画。第一幕固定当前财富，第二幕让每个策略沿自己的财富状态调整仓位，最后对照三组终端财富的理论均值与方差。参数为本文的教学设定。</figcaption>
</figure>

[下载动画 MP4](/files/randomized-policies-entropy/mv-temperature.mp4) · [下载数值模型与 Manim 源码](/files/randomized-policies-entropy/mv-temperature-source.zip)

**先固定状态，看买多少。** 模型含一只股票和一个无风险账户。取期限 <span markdown="0">\(T=1\)</span> 年、初始贴现财富 <span markdown="0">\(x_0=1\)</span>、目标 <span markdown="0">\(z=1.05\)</span>，股票的年化漂移和波动率分别为 <span markdown="0">\(\mu=0.12\)</span> 和 <span markdown="0">\(\sigma=0.20\)</span>，无风险利率 <span markdown="0">\(r=0.02\)</span>，因此 <span markdown="0">\(\rho=(\mu-r)/\sigma=0.5\)</span>。为满足终端均值约束，引入 <span markdown="0">\(w=z+(z-x_0)/(e^{\rho^2T}-1)\approx1.2260\)</span>。选定目标后，三组温度共用这个 <span markdown="0">\(w\)</span>。给定时刻 <span markdown="0">\(t\)</span> 和贴现财富 <span markdown="0">\(x\)</span>，论文式 (26) 给出的最优风险资产持仓**金额** <span markdown="0">\(U\)</span> 满足

<div class="study-equation">
\[
\begin{aligned}
m(x)&=\frac{\rho}{\sigma}(w-x),&
s_\lambda^2(t)&=\frac{\lambda}{2\sigma^2}e^{\rho^2(T-t)},\\
U\mid (t,x)&\sim\mathcal N\!\left(m(x),s_\lambda^2(t)\right)
\qquad(\lambda>0).
\end{aligned}
\]
</div>

期初三组的持仓中心都是 **0.5651 个贴现货币单位**。零温策略把全部概率放在这一点。其余两组的标准差分别为 **0.4006** 和 **0.8013**。温度提高四倍，标准差恰好翻一倍。正态分布延伸到零以下，是因为原模型允许做空。即使温度固定，随着到期日临近，式中的时间因子也会减小。

**再放开状态，看财富怎么走。** 将持仓的均值和二阶矩代入松弛状态方程，得到原文式 (27) 的一维表示：

<div class="study-equation">
\[
dX_t^\lambda
=\rho^2(w-X_t^\lambda)\,dt
+\sqrt{\rho^2(w-X_t^\lambda)^2+
       \frac{\lambda}{2}e^{\rho^2(T-t)}}\,dB_t .
\]
</div>

动画把一年分成 252 个等长步，用 Euler–Maruyama 方法近似这条**连续时间**方程，路径随机种子固定为 42。三条线共用同一组布朗增量，以便看到扩散系数改变后，同一次冲击怎样传到财富上。这是为比较而选的噪声耦合。每条线表示一条松弛财富样本路径，不能把它读成在同一条真实股价记录上逐笔成交的账户流水。一旦三条线分开，同一时刻的 <span markdown="0">\(X_t^\lambda\)</span> 不同，各自反馈的持仓中心 <span markdown="0">\(m(X_t^\lambda)\)</span> 也会不同。

**最后看许多次投资的结果。** 在相同的均值约束下，三档温度的理论终端均值都是 <span markdown="0">\(z=1.05\)</span>。由财富方程的矩方程可得

<div class="study-equation">
\[
\operatorname{Var}(X_T^\lambda)
=\frac{(z-x_0)^2}{e^{\rho^2T}-1}+\frac{\lambda T}{2}.
\]
</div>

| 探索温度 | 期初持仓标准差 | 理论终端财富方差 | 比零温多出的方差 |
|---:|---:|---:|---:|
| 0 | 0 | 0.008802 | 0 |
| 0.01 | 0.4006 | 0.013802 | 0.005 |
| 0.04 | 0.8013 | 0.028802 | 0.020 |

零温时仓位已确定，股票本身仍有风险，所以第一行的终端财富方差仍然为正。温度升高后，某一条样本路径可能比低温路径更接近目标。模型给出的是**总体方差的增量**。因为三组具有相同的终端均值，这个增量也正是去掉熵后、按原均值–方差目标评价的探索代价。[Wang 与 Zhou，定理 3.1、3.4 及式 (26)–(27)、(33)](https://doi.org/10.1111/mafi.12281)

若想核对模拟，把下载的源码解压后运行 `python mv_temperature_model.py`。在独立于展示路径的 10 万组模拟中，三组样本均值依次为 1.0496、1.0496、1.0494，样本方差约为 0.0090、0.0141、0.0293。表格列的是连续时间理论值，模拟同时含有限样本波动与网格误差。

### 训练中改变温度，有哪些模拟和回测证据？
{: #temperature-evidence}

**不知道参数时，可以在同一算法里改变温度。** 同文 §5 的图 5 使用平稳模拟市场，股票漂移为 <span markdown="0">\(-30\%\)</span>，波动率为 10%。一组训练始终用 <span markdown="0">\(\lambda=2\)</span>，另一组也从 2 起步，随后按训练回合降温。用最后 2,000 个终端财富样本计算，夏普比率由 **3.039 升至 3.243**。两组都保留了探索，图中检验的是在这个场景里怎样安排探索。这里的“后来”指训练回合逐渐增加，和一笔投资在期限 <span markdown="0">\(T\)</span> 内逐渐临近到期是两只不同的钟。[Wang 与 Zhou，§5.3 图 5](https://doi.org/10.1111/mafi.12281)

**用历史行情时，还要看训练动作和成交动作是否相同。** Huang、Jia 与 Zhou（2026 年修订稿，*Management Science* 已接收）假定投资者的交易不影响市场价格，因而能在同一段已观察到的价格上，计算抽到不同头寸时各自会有怎样的财富。作者从高斯策略抽样用于训练，以学得的**条件均值**执行组合。他们从持续上市且有完整数据的标普成分股中构造股票池，每次随机抽 10 只，共 100 组。用 1990 年代数据预训练，2000 年初至 2019 年底做样本外月度调仓。下表取自作者修订稿 v5 表 1 的无交易成本结果。[Huang、Jia 与 Zhou，§§4.3、5.1–5.2 和表 1](https://arxiv.org/html/2412.16175v5)

| 样本外策略 | 年化收益率 | 夏普比率 | 最大回撤 |
|---|---:|---:|---:|
| 连续时间 RL 组合（CTRL） | 12.211% | 0.531 | 62.1% |
| 同批股票等权组合 | 10.343% | 0.483 | 58.5% |

CTRL 有较高的夏普比率，也经历了较深的最大回撤。若要从这两行追问“有多少增益来自熵”，更贴题的是同一论文的附录 H.6 表 13。把训练温度从基准 0.1 调到一半或两倍，在这组无成本回测里，各档夏普比率保留三位小数**都是 0.531**，年化收益介于 **12.210% 与 12.212%**。因此，在这段正温度区间内，结果对温度的选择相当稳定。由于该表没有零温度组，表 1 中两种策略的差额也就不能单独归给熵。[Huang、Jia 与 Zhou，附录 B.2、H.6 表 13](https://arxiv.org/html/2412.16175v5)

<figure>
  <a href="/files/randomized-policies-entropy/entropy-evidence.png"><img src="/files/randomized-policies-entropy/entropy-evidence.png" alt="模拟市场里，固定温度和降温的夏普比率分别为 3.039 和 3.243。美股无成本回测中，五档正温度的夏普比率保留三位小数均为 0.531。" loading="lazy"></a>
  <figcaption>图 3　按 Wang 与 Zhou 图 5 报告的夏普比率及 Huang、Jia 与 Zhou 修订稿表 13 绘制。左图比较两种训练安排，右图比较基准温度的五个倍数。两幅图的纵轴刻度不同。</figcaption>
</figure>

回到开头：如果今天已知道最佳仓位，给别的仓位留概率，会付出可算的原目标损失。如果今天还在估计哪种仓位好，保留概率能让明天的判断多一些观测。要在一篇论文里分清这两种作用，可以看它最后**用什么给策略打分**：目标里含熵的值衡量正则化问题解得怎样，删掉熵后的损失衡量执行探索的代价，样本外比较则衡量训练与交易合起来在那段行情里的表现。
