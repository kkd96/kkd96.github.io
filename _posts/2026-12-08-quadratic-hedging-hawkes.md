---
title: "跳跃成簇时，股票能对冲多少风险？从均方对冲到 Hawkes 市场"
date: 2026-12-08 00:00:00 -0700
lang: zh-CN
permalink: /blog/quadratic-hedging-hawkes/
categories: [blog]
excerpt: "从七种对冲准则的公式、原始文献与近期结果出发，比较复制成本、兑付概率和剩余误差，再读自激跳跃市场中的分位数对冲、方差互换与期权对冲。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

一份合约到期要付多少钱，和卖方今天应当留多少钱，是两个问题。如果承诺无论哪种市场情形都能兑付，资金得足以覆盖最难对冲的情形。如果资金已经给定，则可以争取尽可能多的情形足额兑付，也可以优先压低金额最大的亏空。要比较几种“最优对冲”，先得说明允许哪一种误差。

## 同一笔负债，七种对冲准则
{: #hedging-criteria}

以下从卖方角度出发。<span markdown="0">\(H\)</span> 是到期负债，<span markdown="0">\(S\)</span> 是贴现资产价格，<span markdown="0">\(x\)</span> 是初始现金，<span markdown="0">\(\vartheta\)</span> 是根据交易前信息选择的持仓。在表中采用自融资策略的各行，交易收益为 <span markdown="0">\(G_t(\vartheta)=\int_0^t\vartheta_s\,dS_s\)</span>，到期财富为 <span markdown="0">\(V_T=x+G_T(\vartheta)\)</span>。记 <span markdown="0">\(D=H-V_T\)</span>，所以 <span markdown="0">\(D>0\)</span> 表示短缺，<span markdown="0">\(D^+=\max(D,0)\)</span>。局部风险最小化另允许累计净投入 <span markdown="0">\(C_t\)</span> 随时间变化，因而使用 <span markdown="0">\(V_t=C_t+G_t(\vartheta)\)</span>。表中的策略均须满足相应模型的可容许性及可积性要求。在分位数与有效对冲两行，设 <span markdown="0">\(H\geq0\)</span>，预算上限为 <span markdown="0">\(b\)</span>，并要求财富过程非负。

<div markdown="1" style="max-width: 100%; overflow-x: auto;" role="region" aria-label="七种对冲准则与参考文献" tabindex="0">

| 对冲准则 | 数学表述 | 评价什么 | 参考文献 |
|---|---|---|---|
| 完全复制 | 求 <span markdown="0">\((x,\vartheta)\)</span> 使 <span markdown="0">\(V_T=H\)</span> 几乎必然成立 | 每种有概率意义的情形都恰好兑付。若能复制，无套利给出复制成本 | [Black–Scholes 1973](https://doi.org/10.1086/260062) · [Fernholz–Fernholz 2026](https://doi.org/10.1007/s00780-026-00597-5) |
| 卖方超对冲 | <span markdown="0">\(\pi_{\rm sup}(H)=\inf\{x:\exists\,\vartheta,\ V_T\geq H\ \text{a.s.}\}\)</span> | 可以有盈余，要求到期足额覆盖。价格是满足保证所需的最低资金 | [El Karoui–Quenez 1995](https://doi.org/10.1137/S0363012992232579) · [Choulli–Lepinette 2026](https://doi.org/10.1007/s00780-026-00599-3) |
| 分位数对冲 | <span markdown="0">\(\sup_{0\leq x\leq b,\,\vartheta}\mathbb P(V_T\geq H)\)</span> | 同一预算下，哪种策略的兑付成功概率最高？也可反过来给定成功概率，求最低资金 | [Föllmer–Leukert 1999](https://doi.org/10.1007/s007800050062) · [Houssard 等 2026](https://doi.org/10.2139/ssrn.5962514) |
| 有效对冲（短缺损失） | <span markdown="0">\(\inf_{0\leq x\leq b,\,\vartheta}\mathbb E[\ell(D^+)]\)</span> | 指定递增损失函数 <span markdown="0">\(\ell\)</span>，取 <span markdown="0">\(\ell(0)=0\)</span>。短缺越大，损失越大，超额覆盖的损失为零 | [Föllmer–Leukert 2000](https://doi.org/10.1007/s007800050008) · [Motte–Hainaut 2025](https://doi.org/10.1016/j.insmatheco.2025.103116) |
| 全局均方对冲 | 固定 <span markdown="0">\(x\)</span>，求 <span markdown="0">\(\inf_\vartheta\mathbb E[D^2]\)</span>；若资金也可选，再对 <span markdown="0">\(x\)</span> 取下确界 | 自融资组合追踪支付。少付和多付同样金额，平方误差相同 | [Černý–Kallsen 2007](https://doi.org/10.1214/009117906000000872) · [Callegaro 等 2026](https://doi.org/10.1287/moor.2024.0804) · [Wang–Wang 2026](https://arxiv.org/abs/2609.08541v1) |
| 局部风险最小化 | 要求 <span markdown="0">\(V_T=H\)</span>，允许追加资金；用 <span markdown="0">\(R_t=\mathbb E[(C_T-C_t)^2\mid\mathcal F_t]\)</span> 衡量未来成本，比较局部策略扰动 | <span markdown="0">\(C_t=V_t-G_t(\vartheta)\)</span> 是截至 <span markdown="0">\(t\)</span> 的累计净投入。需要控制的是今后还要追加多少资金 | [Föllmer–Sondermann 1986](https://www2.mathematik.hu-berlin.de/~foellmer/papers/Foellmer_Sondermann.pdf) · [Arai 2026](https://doi.org/10.1080/14697688.2026.2745593) |
| 指数效用对冲 | 固定 <span markdown="0">\(x\)</span>，求 <span markdown="0">\(u_H(x)=\sup_\vartheta\mathbb E[-e^{-\alpha(V_T-H)}]\)</span>，<span markdown="0">\(\alpha>0\)</span> | 按卖方的风险厌恶系数权衡净财富。无差异卖价 <span markdown="0">\(p\)</span> 满足 <span markdown="0">\(u_H(x+p)=u_0(x)\)</span> | [Mania–Schweizer 2005](https://doi.org/10.1214/105051605000000395) · [Becherer 等 2026](https://arxiv.org/abs/2612.00558v1) |

</div>

### 七种准则的近期结果
{: #recent-hedging-results}

以下按表中顺序选取截至 2026 年 12 月 9 日可核对的代表性研究。同一笔支付在不同准则下可以有不同的“最优”资金和持仓；读每项结果时，先看作者固定了预算、成功概率，还是到期支付本身。

#### 完全复制：怎样检验一个候选价值过程？

Black 与 Scholes 的经典例子里，交易员按期权价值对股价的导数 Delta 持股，其余资金放在银行账户。Fernholz 与 Fernholz（2026）把检验对象换成多资产连续 Itô 市场中的一个候选价值函数 <span markdown="0">\(f(t,S_t)\)</span>。对满足其正则性和持仓条件的组合生成函数，从 <span markdown="0">\(f(0,S_0)\)</span> 出发，生成的自融资组合能在整个期限跟踪 <span markdown="0">\(f(t,S_t)\)</span>，当且仅当沿实际资产路径的漂移修正为零。这个条件就是带实际协方差和无风险利率的广义 Black–Scholes 方程。若终值等于 <span markdown="0">\(H\)</span>，这笔负债便有了复制策略。使用这笔初资，最小均方误差为零。若复制组合的多空两侧和相应的套利交易都可容许，无套利还要求超对冲价格等于复制成本。[Fernholz 与 Fernholz，命题 5.2、推论 5.3](https://doi.org/10.1007/s00780-026-00597-5)

#### 卖方超对冲：若交易会在违约时停止，要覆盖哪笔钱？

经典对偶定理把覆盖保证写成价格。在无摩擦市场中，若贴现价格局部有界、等价局部鞅测度集合 <span markdown="0">\(\mathcal M_e\)</span> 非空，对有界非负支付有 <span markdown="0">\(\pi_{\rm sup}(H)=\sup_{Q\in\mathcal M_e}\mathbb E^Q[H]\)</span>。Choulli 与 Lepinette（2026）处理的是离散交易、合约可能提前终止的情形。设违约发生时支付一笔回收额，存续时则继续承担合约。在论文的无即时获利与可积性条件下，若当期违约与继续存续均有可能，向前一期递推时，要先取回收额与存续覆盖额中的较大者，再计算覆盖这笔钱的一期成本。这样，即使合约的终止时间事先未知，卖方依然能逐期计算提供保证的资金下界。[Kramkov（1996）](https://www.math.cmu.edu/~kramkov/publications/PTRF_96.pdf) · [Choulli 与 Lepinette，期刊版](https://doi.org/10.1007/s00780-026-00599-3) · [作者版，式 (5.21)、定理 5.9](https://arxiv.org/html/2401.05713v1#S5.SS2)

#### 分位数对冲：允许失败以后，超对冲还能怎么用？

对非负支付和非负财富，设 <span markdown="0">\(p\)</span> 为要求的成功概率，<span markdown="0">\(A\)</span> 为选定的成功事件。只需保证在 <span markdown="0">\(A\)</span> 上足额支付，就可以把求最低初资的问题写成

<div class="study-equation">
\[
v(p)=\inf_{A\in\mathcal F_T:\,\mathbb P(A)\geq p}
               \pi_{\rm sup}\!\left(H\,\mathbf 1_A\right).
\]
</div>

这个式子把两个决定分开了。先选择哪些情形必须赔足，再计算保证这些情形所需的资本。取 <span markdown="0">\(p=1\)</span> 就回到原支付的超对冲；在经典完备市场里，选择 <span markdown="0">\(A\)</span> 可化为 Neyman–Pearson 检验。Houssard、Ly Vath 与 Scotti 在 2026 年公开的预印本中，把这种表示用于带标记、自激跳扩散的不完备市场，证明欧式支付的分位数对冲价格关于所研究的空间变量连续，并为相应的 HJB 方程建立比较原理。这给出了另一个研究跳跃聚集的角度：这里固定的是兑付概率，后文两篇 Hawkes 论文固定的是均方损失准则。[Föllmer 与 Leukert（1999）](https://doi.org/10.1007/s007800050062) · [Houssard、Ly Vath 与 Scotti，预印本](https://doi.org/10.2139/ssrn.5962514)

在没有跳跃的完备马尔可夫扩散市场中，Bénézet、Nefzaoui-Blanchard 与 Pulido（2026 年 11 月预印本）给出了数值计算的精度界。对 Lipschitz 支付及相应正则系数，他们用取值在 <span markdown="0">\([0,1]\)</span> 的鞅记录成功概率，触及端点即停止该控制。时间分段常值近似的价格误差指数可以从下方任意接近 <span markdown="0">\(1/8\)</span>；若原问题的控制已先验有界，则可接近 <span markdown="0">\(1/4\)</span>。这两个数描述时间离散误差的衰减速度。[定理 3.14、推论 3.16](https://arxiv.org/html/2611.26673v1#S3)

#### 有效对冲：同样的失败概率，亏空可能相差多少？

设 <span markdown="0">\(D=H-V_T\)</span>。分位数对冲只看 <span markdown="0">\(\mathbb P(D>0)\)</span>；线性短缺损失看的是 <span markdown="0">\(\mathbb E[D^+]=\int_0^\infty\mathbb P(D>z)\,dz\)</span>。后一个公式把所有短缺金额都算进来。一套策略可以让失败次数很少，却在那几次留下很大的缺口。

Motte 与 Hainaut（2025）研究与股价挂钩的寿险组合，给付还取决于一组独立投保人中有多少人存活。预算给定后，他们把问题化为先选择各赔付层的覆盖比例，再为调整后的金融支付做超对冲。对线性损失和单侧平方损失，最优覆盖比例都可以用对偶变量刻画，且取决于保单数量和金融风险。它与上一行共用“先改支付、再做对冲”的办法；分位数准则选择在哪些情形赔足，短缺准则还要决定没有赔足时赔多少。[Motte 与 Hainaut，期刊版](https://doi.org/10.1016/j.insmatheco.2025.103116) · [作者版，定理 4.1、命题 4.1–4.2](https://research.dial.uclouvain.be/bitstreams/07505314-cb5a-4f08-ab78-3e19bc7bcbc7/download#page=11)

#### 全局均方对冲：多给交易员几只期权，能少留多少误差？

全局平方损失比单侧平方损失多算一项：<span markdown="0">\(D^2=(D^+)^2+(D^-)^2\)</span>，其中 <span markdown="0">\(D^-=\max(-D,0)\)</span> 是超额覆盖。把支付投影到可达收益空间上，可以算出多一种交易工具能消去多少平方误差。Callegaro 等在含自激跳跃的市场中研究动态股票和静态期权如何对冲方差互换；Wang 与 Wang 则在粗糙 Hawkes–Heston 市场中保持可交易股票不变，证明近似头寸的均方误差收敛到原市场的最优值。两项研究分别改变了工具集合与计算头寸的方法。[Callegaro 等，MOR](https://doi.org/10.1287/moor.2024.0804) · [Wang 与 Wang，预印本](https://arxiv.org/abs/2609.08541v1)

Di Tella、Keller-Ressel 与 Ongarato（2026 年 10 月预印本）给出了一个可量化的对照。在连续的粗糙 Heston 方差互换模型中，他们从 21 个欧式期权里挑选 3 个，只做多这几只期权，同时动态交易股票。表 4 的三组参数下，相对仅交易股票，误差方差分别下降 **96.22%、98.44%、99.29%**。这三个百分比对应 Hurst 指数 0.1、0.3、0.5，最后一组为经典 Heston 对照。它们来自特定工具、参数和算例，不能直接套用于下文的自激跳跃模型。[原文第 5 节，式 (5.5)、表 4](https://arxiv.org/html/2610.13543v1#S5.SS2)

#### 局部风险最小化：按约结清后，哪部分成本还要从外部筹集？

Föllmer 与 Sondermann 在鞅市场中用正交分解回答这个问题。同一测度下，若贴现股票是平方可积鞅、初资取 <span markdown="0">\(\mathbb E[H]\)</span>，全局均方对冲与风险最小化可以给出相同的股票持仓。全局方法将正交部分记作终端复制误差，后一种方法允许调整累计投入，从而在到期交付 <span markdown="0">\(H\)</span>。带漂移时，Föllmer–Schweizer 分解的正交条件针对的是价格的鞅部分，两种方法的持仓一般会分开。[Föllmer 与 Sondermann（1986）](https://www2.mathematik.hu-berlin.de/~foellmer/papers/Foellmer_Sondermann.pdf) · [Pham（2000）](https://doi.org/10.1007/s001860050091)

Arai（2026）在具有独立增量、跳跃规律随日历时间变化的纯跳市场中，给出了欧式看涨期权的局部风险最小持仓。计算时，对每种跳幅引起的期权支付变化取条件期望，再按股票相对跳幅和跳跃核加权。这里的跳跃核随时间预先给定。对于到达强度会被事件本身推高的 Hawkes 市场，Wang、Shen、Qian 与 Yang 已为投资连结型生存险和定期寿险给出局部风险最小策略的闭式表达。另一个例子来自 Biagini、Gnoatto 与 Oberpriller：在缺少工具对冲银行或交易对手自身违约的模型中，倒向方程给出风险资产持仓，两类违约鞅产生的正交成本仍由资金账户承担。[Wang 等（2022）](https://doi.org/10.3934/jimo.2021072) · [Arai，定理 4.2、式 (4.5)](https://arxiv.org/html/2602.17090v1#S4.SS2) · [Biagini 等，2026 年修订版，定理 4.2](https://arxiv.org/html/2502.12774v3#S4)

#### 指数效用对冲：接下一小笔新负债，第一笔交易怎样调整？

Becherer、Hesse 与 Tangpi 的 2026 年预印本给出了两个互补的联系。固定负债、改变风险厌恶，会得到后文详述的超对冲和二次对冲均衡。反过来，**固定风险厌恶，只改变负债规模**：将已有负债 <span markdown="0">\(\xi\)</span> 改为 <span markdown="0">\(\xi+\varepsilon B\)</span>。作者在这项敏感性分析中假设初始信息平凡，风险厌恶 <span markdown="0">\(\alpha>0\)</span> 和竞争权重 <span markdown="0">\(\rho\ne1\)</span> 为确定常数。对有界支付扰动 <span markdown="0">\(B\)</span>，指数效用均衡持仓关于 <span markdown="0">\(\varepsilon\)</span> 的一阶变化，正是对 <span markdown="0">\(B\)</span> 做二次对冲的均衡持仓。这个平方损失要按原负债 <span markdown="0">\(\xi\)</span> 所对应的边际效用测度计算，同行基准仍按真实测度计算。因此，即使风险厌恶并不小，二次对冲也能描述一笔小额新增业务带来的边际交易。[原文第 5 节，命题 5.2 及其后讨论](https://arxiv.org/html/2612.00558v1#S5)

### 用同一笔现金赔付比较资金要求

**一笔只有两种结果的赔付。** 设市场中只能持有零利率现金，<span markdown="0">\(H\)</span> 以 1% 的概率等于 100，其余时候为 0。完全复制无解；超对冲需要 100。若预算为 1，持有 1 的兑付成功率已经达到 99%，但一旦出险仍短缺 99，期望短缺为 0.99。把预算从 1 增至 2，成功率仍是 99%，期望短缺却降到 0.98。若让交易员自己选现金以最小化均方误差，答案恰是 <span markdown="0">\(x=\mathbb E[H]=1\)</span>，最小平方误差为 <span markdown="0">\(\operatorname{Var}(H)=99\)</span>。这里 0.99 的单位是货币，99 的单位是货币的平方。

同一个例子还可以算出效用无差异卖价。对没有其他交易机会的卖方，<span markdown="0">\(u_H(x+p)=u_0(x)\)</span> 给出

<div class="study-equation">
\[
p_\alpha=\frac{1}{\alpha}\log\!\left(0.99+0.01e^{100\alpha}\right).
\]
</div>

当 <span markdown="0">\(\alpha\downarrow0\)</span> 时，价格趋于平均赔付 1。当 <span markdown="0">\(\alpha\uparrow\infty\)</span> 时，价格趋于保证兑付所需的 100。这个例子只需计算两个状态。在有动态交易、又有其他投资者参与竞争的市场，价格和持仓各自怎样收敛，就成了下面这篇预印本研究的问题。

## 风险厌恶如何连接超对冲和二次对冲？
{: #risk-aversion}

Mania 与 Schweizer（2005）在连续滤过的半鞅市场中研究单个投资者，借助二次倒向随机微分方程刻画指数效用无差异价格，并研究风险厌恶趋于零或无穷时价格与对冲策略的极限。Becherer、Hesse 与 Tangpi（2026）把问题推进到均值场博弈：若卖方还在意自己的业绩相对同行如何，她为新负债多留的资金、多做的交易，会趋向哪一种对冲？[Mania 与 Schweizer（2005）](https://doi.org/10.1214/105051605000000395) · [Becherer、Hesse 与 Tangpi，预印本 v1](https://arxiv.org/abs/2612.00558v1)

在这篇预印本的布朗市场中，负债同时暴露于共同风险和个体风险。给定同行业绩 <span markdown="0">\(F\)</span>，投资者面对的调整后负债是 <span markdown="0">\(\xi+\rho F\)</span>，其中 <span markdown="0">\(\rho\)</span> 衡量她在意相对业绩的程度。对冲博弈里的 <span markdown="0">\(F\)</span> 要等于均衡交易收益在公共信息下的条件期望。写 <span markdown="0">\(G_{t,T}(\vartheta)=G_T(\vartheta)-G_t(\vartheta)\)</span>，两种极限博弈在每个时点 <span markdown="0">\(t\)</span> 分别求

<div class="study-equation">
\[
\begin{aligned}
X_t^{\rm sup}
&=\operatorname*{ess\,inf}\{x_t:\exists\,\vartheta,
     x_t+G_{t,T}(\vartheta)\geq\xi+\rho F\ \text{a.s.}\},\\
(X_t^{(2)},\vartheta^{(2)})&\in
\operatorname*{arg\,min}_{x_t,\,\vartheta}
\mathbb E^Q\!\left[(x_t+G_{t,T}(\vartheta)-\xi-\rho F)^2
                  \mid\mathcal F_t\right].
\end{aligned}
\]
</div>

当前资本 <span markdown="0">\(x_t\)</span> 可依当时的信息选择。两行的 <span markdown="0">\(F\)</span> 都要用各自博弈的均衡策略重新计算。作者在真实测度 <span markdown="0">\(P\)</span> 下计算同行平均，在文中指定的等价鞅测度 <span markdown="0">\(Q\)</span> 下计算条件均方误差；指数效用博弈的同行基准还计入初始禀赋。在论文的有界负债、有界竞争权重及 <span markdown="0">\(\mathbb E^P[\rho]\ne1\)</span> 等假设下，三种博弈各有唯一均衡。[原文定义 2.4、2.6、2.8 与定理 2.5、2.7、2.9](https://arxiv.org/html/2612.00558v1#S2.SS3)

作者比较承接负债和没有这笔负债时的两个指数效用均衡。**补偿资本**是让最优相对效用保持一致需要补入的钱，**额外持仓**是两种均衡持仓之差。论文用风险暴露 <span markdown="0">\(\theta=\Sigma^\top\vartheta\)</span> 报告持仓收敛，其中 <span markdown="0">\(\Sigma=\operatorname{diag}(S)\sigma\)</span>，<span markdown="0">\(\sigma\)</span> 为收益波动率矩阵。对确定的风险厌恶系数 <span markdown="0">\(\alpha\)</span>，有两个不同的极限。

- 当 <span markdown="0">\(\alpha_n\uparrow\infty\)</span>，补偿资本在每个固定时点弱收敛到均值场超对冲价格，额外持仓在 <span markdown="0">\(L^p(P\otimes dt)\)</span> 中强收敛到超对冲持仓（<span markdown="0">\(0\lt p\lt 2\)</span>）。[定理 2.10](https://arxiv.org/html/2612.00558v1#S2.SS3)
- 当 <span markdown="0">\(\alpha\downarrow0\)</span>，补偿资本和额外持仓分别趋于均值场二次对冲价格和持仓。定理给出 <span markdown="0">\(O(\alpha)\)</span> 的误差界，分别以资本过程的 <span markdown="0">\(\mathbb S^p\)</span> 范数与持仓的 BMO 范数衡量。即使投资者在没有负债时也愿意持有风险资产，这个结论仍准确描述了她为新增负债做的那部分交易。[定理 2.12、式 (2.7)–(2.8)](https://arxiv.org/html/2612.00558v1#S2.SS3)

接下来回到跳跃市场中的单个交易员。卖出方差互换，要按已实现方差与约定水平的差额结算；股票先涨后跌，即使最终回到原价，两段波动仍计入支付。交易员只能用跳前已有的持仓应对这一跳。选定均方误差作为准则后，才可以量化静态加入一只期权能减少多少风险，以及粗糙模型算出的近似股票持仓在原市场中表现如何。[Callegaro 等的 MOR 论文](https://doi.org/10.1287/moor.2024.0804) · [Wang 与 Wang 的预印本](https://arxiv.org/abs/2609.08541v1)

## 股票能解释多少支付？用正交投影求均方对冲
{: #definition}

把视角收回到一笔平方可积的负债 <span markdown="0">\(H\)</span>。资金 <span markdown="0">\(x\)</span> 给定后，最优头寸能把支付与自融资财富之间的差距缩小到

<div class="study-equation">
\[
v_H(x)=\inf_{\vartheta\in\mathcal A}
\mathbb E\!\left[(H-x-G_T(\vartheta))^2\right].
\]
</div>

<span markdown="0">\(\mathcal A\)</span> 指市场允许的策略，这里取能产生平方可积收益的可容许策略。在下文的单只股票鞅模型中，具体要求 <span markdown="0">\(\mathbb E^Q\int_0^T\vartheta_t^2\,d\langle S\rangle_t<\infty\)</span>，从而累计收益是平方可积鞅。平方使少付和多付同样计入误差，也使一次大的偏差比几次小偏差受到更重的惩罚。在可达收益构成闭线性子空间时，最优收益就是 <span markdown="0">\(H-x\)</span> 在该空间上的正交投影。最小值为零意味着以资金 <span markdown="0">\(x\)</span> 可以几乎必然地复制到期支付。若初资也能选择，再对 <span markdown="0">\(x\)</span> 取最小值，得到资金和头寸都已最优时的残余风险。[Pham（2000），连续时间二次对冲综述](https://doi.org/10.1007/s001860050091)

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

如果行动本身会改变下一次出险的概率，对冲之外还可以做预防。续篇比较投保人的预防、再保险与市场对冲，并核对两篇 SICON 论文的强度模型和指数矩条件。[续篇《一次索赔之后，预防还有多大价值？Hawkes 控制与金融保险》](/blog/hawkes-control-insurance/)
