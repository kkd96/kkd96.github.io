---
title: "一次索赔之后，预防还有多大价值？Hawkes 控制与金融保险"
date: 2026-12-10 00:00:00 -0700
lang: zh-CN
permalink: /blog/hawkes-control-insurance/
categories: [blog]
excerpt: "从两篇 SICON 论文看预防如何改变索赔强度，再保险和对冲如何改变损失敞口，以及一条 Poisson 指数公式为何影响 Hawkes 模型的可积性。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

企业发生第一笔设备损失后，可以加紧巡检，也可以购买更多保险。巡检可能减少第二起事故；提高保险覆盖率会减少第二次事故留给企业的账单。两种行动都可能在首笔索赔发生后变得更有价值，却通过不同的机制起作用。读 Hawkes 控制论文时，可以从一个可检验的问题入手：**给定同一段事故历史，换一种行动，下一小段时间内的索赔到达概率会不会改变？**

围绕 Matteo Brachetta、Giorgia Callegaro、Claudia Ceci、Carlo Sgarra 和 Alessandra Cretarola 的一系列工作，这个问题有两种答案。两篇发表于 *SIAM Journal on Control and Optimization*（SICON）的保险论文都研究了可以改变索赔频率的预防行为。同一批作者研究再保险、资产对冲时，也经常固定市场或索赔机制，只优化决策者承担的风险。如果把整个研究方向都归为“强度受控”，会漏掉这些工作之间最值得比较的地方。[SICON 2025](https://doi.org/10.1137/24M1699413) · [SICON 2026](https://doi.org/10.1137/25M178242X) · [部分信息再保险](https://doi.org/10.1007/s00780-023-00523-z) · [半静态对冲](https://doi.org/10.1287/moor.2024.0804)

上一篇从投资者的角度讨论怎样用股票和期权覆盖跳跃风险。这里把视角移到投保人一侧：如果今天的行动能够改变明天出险的概率，最优决策会怎样变化？[上一篇《跳跃成簇时，股票能对冲多少风险？从均方对冲到 Hawkes 市场》](/blog/quadratic-hedging-hawkes/)

## 一场事故改变什么，一项决策又改变什么？

设 <span markdown="0">\(N_t\)</span> 是截至 <span markdown="0">\(t\)</span> 的索赔次数，<span markdown="0">\(m(dt,dz)\)</span> 记录发生时间和原始损失金额 <span markdown="0">\(z\)</span>。若给定历史，索赔的可预测强度为 <span markdown="0">\(\lambda_{t-}\)</span>，单次损失的条件分布为 <span markdown="0">\(F(dz)\)</span>，则 <span markdown="0">\(m\)</span> 的补偿子为 <span markdown="0">\(\lambda_{t-}F(dz)\,dt\)</span>。用指数核表示的动态传染模型可以写为

<div class="study-equation" markdown="0">
\[
d\lambda_t=\alpha(\bar\lambda-\lambda_t)dt
 +\int \ell(z)\,m(dt,dz)+\int y\,m^{\rm ext}(dt,dy).
\]
</div>

一笔索赔使强度上升 <span markdown="0">\(\ell(z)\)</span>，随后按速率 <span markdown="0">\(\alpha\)</span> 衰减，这是自激。一次外部冲击也能提高随后索赔的强度，哪怕当时没有任何索赔。取掉外部冲击得到标记 Hawkes 模型；取掉自激项，并以独立外部冲击驱动强度，就得到散粒噪声强度的 Cox 模型。正因为在 Hawkes 模型中索赔会改变自己的未来强度，不能把整条强度路径当作事先给定的外部环境，再直接套用条件 Poisson 公式。[Dassios 与 Zhao，动态传染模型](https://doi.org/10.1239/aap/1316792671)

<div markdown="1" style="max-width: 100%; overflow-x: auto;" role="region" aria-label="Hawkes 模型中决策的作用" tabindex="0">

| 决策 | 在方程中寻找什么 | 保险或金融含义 |
|---|---|---|
| 分保、持仓、分红或注资 | 改变净赔付、交易收益或现金余额，原始事件的补偿子保持给定 | 同一串事故可以产生不同的终值财富 |
| 降低事故频率 | 行动进入受控补偿子 <span markdown="0">\(\lambda^u_{t-}F(dz)\,dt\)</span> | 当期少发生一次事故，也少了它随后可能激起的索赔 |
| 减轻事故损失 | 行动进入每次现金损失 <span markdown="0">\(g(u,z)\)</span> | 若强度仍由原始标记 <span markdown="0">\(z\)</span> 驱动，减损只直接改变当次损失；若激发量也写成 <span markdown="0">\(\ell(g(u,z))\)</span>，减损还会影响未来频率 |
| 只观察到索赔记录 | 决策者面对的强度是给定可见历史的条件期望 | 即便行动不改变事故规律，每来一笔索赔，估计和最优决策仍会调整 |

</div>

“自激”描述事件对未来事件的影响，“受控”描述行动对事件规律的影响。一个投资者可以紧盯强度调整仓位，同时对下一次跳跌的到达率毫无影响。

## SICON 2025：今天选合同，明天还可以调整预防努力

Brachetta、Callegaro、Ceci 和 Sgarra 研究投保人的问题。期初选定比例自留率 <span markdown="0">\(u\in[0,1]\)</span> 并支付保费 <span markdown="0">\(\Pi(u)\)</span>；合约期内每次出险自付 <span markdown="0">\(uz\)</span>，可以随历史调整预防投入 <span markdown="0">\(e_t\)</span>，以速率 <span markdown="0">\(c(e_t)\)</span> 支付成本。保险人还可以在期末支付与合约、历史有关的返还 <span markdown="0">\(\xi^u\)</span>。两个控制的时间尺度不同：合同签订后自留率固定，预防仍可在每个时点调整。[Optimal Self-Protection via BSDEs for Risk Models with Jump Clusters，SICON 63(6), 3990–4017，§§2–3](https://doi.org/10.1137/24M1699413)

这个合同结构有一个值得对照的前例。Bensalem、Hernández-Santibáñez 和 Kazi-Tani 在一类复合 Poisson 损失模型中证明，没有期末返还时，最优努力可以退化为常数。在自激环境下，即使合同条款不变，最近一次索赔也可能改变今天预防的边际收益。2025 年论文第 6 节用确定性等价的另一条 BSDE 与这一前例作了直接比较。[Bensalem 等，FS 2023](https://doi.org/10.1007/s00780-023-00502-4) · [SICON 2025，§6](https://doi.org/10.1137/24M1699413)

作者把无预防的索赔强度拆成两部分。<span markdown="0">\(\lambda^1\)</span> 含过去索赔留下的激发，<span markdown="0">\(\lambda^2\)</span> 含外部冲击留下的激发，两者各含一部分基准强度。同一个努力 <span markdown="0">\(e\)</span> 可以有两种不同的效力。用左极限写索赔的可预测强度，式 (2.7)–(2.9) 给出

<div class="study-equation" markdown="0">
\[
\lambda^0_{t-}=\lambda^1_{t-}+\lambda^2_{t-},\qquad
\lambda^e_{t-}=\gamma_1(e_t)\lambda^1_{t-}+\gamma_2(e_t)\lambda^2_{t-}.
\]
</div>

例如，外部风暴以给定频率 <span markdown="0">\(\rho\)</span> 到来，企业可以减少风暴过后发生的索赔。公式中的 <span markdown="0">\(\gamma_2\)</span> 改变的是风暴对**索赔到达率**的贡献；风暴计数的到达率仍是 <span markdown="0">\(\rho\)</span>。如果两家企业此刻的总索赔强度相同，一家的风险主要来自近期索赔，另一家的风险主要来自外部冲击，而 <span markdown="0">\(\gamma_1\)</span>、<span markdown="0">\(\gamma_2\)</span> 不同，那么同一笔预防投入带来的即时降幅也会不同。[SICON 2025，式 (2.7)–(2.9)、(2.18)](https://doi.org/10.1137/24M1699413)

目标等价于最小化 <span markdown="0">\(\mathbb E^{P^e}[\exp\{-\eta(X_T^{u,e}+\xi^u)\}]\)</span>。这里 <span markdown="0">\(P^e\)</span> 随努力改变。作者在无预防的参考测度 <span markdown="0">\(P^0\)</span> 上保留同一套索赔和外部冲击坐标，用点过程的似然比改变索赔的概率律。这就是弱形式。固定合同 <span markdown="0">\(u\)</span> 后，鞅最优性原理把问题化为一条由两种补偿跳测度驱动的倒向随机微分方程（BSDE）。解给出价值过程，逐时最大化其生成元给出最优努力。定理 1 负责验证，定理 2 处理方程的存在性，定理 3 将解与价值、策略相连。最后再对一个实变量 <span markdown="0">\(u\)</span> 优化；定理 4 在返还的正则性等条件下给出最优自留率的存在性。[SICON 2025，式 (2.14)、(3.2)、(4.2)、(5.2)，定理 1–4](https://doi.org/10.1137/24M1699413)

为什么策略会出现阈值？生成元中，努力一方面增加当期成本，另一方面用“减少的强度”乘以“一笔索赔引起的价值跳变”。命题 4 在凹性和可微性条件下区分零投入、最大投入和内点解。在线性特例中，最优努力可以取端点。在例 1 额外要求的索赔跳项均值严格为正时，作者把这个选择写成了强度阈值。经济上，观察到的风险构成和出险后的续期价值都重要。这个解释要用到的矩条件和跳项符号，后面分别检查。[SICON 2025，命题 4–5、例 1](https://doi.org/10.1137/24M1699413)

## SICON 2026：防止事故与减轻损失可以同时选择

Ceci 和 Cretarola 让决策者在每个时点选择两种努力。用 <span markdown="0">\(a\)</span> 表示 self-protection，即降低发生频率的投入，用 <span markdown="0">\(b\)</span> 表示 self-insurance，即减轻实际损失的投入。后一个词在这里指花钱使损失变小，例如设置防火分隔。两者各自有持续成本。按式 (2.1)–(2.7)，有

<div class="study-equation" markdown="0">
\[
\nu^{a,b}(dt,dz)=\gamma_1(a_t)\lambda^0_{t-}F(dz)\,dt,
\qquad \text{每次承担的损失}=\gamma_2(b_t)z,
\qquad \inf_{a,b}\mathbb E^{P^{a,b}}[e^{-\eta X_T^{a,b}}].
\]
</div>

两种效力系数都随对应的投入非增。频率努力改变原始索赔的补偿子，减损努力改变财富的跳幅。在文章的 Hawkes 例子 (3.18) 中，未来强度从这次事故继承的激发量仍是 <span markdown="0">\(\ell(z)\)</span>。因此，在同一原始事故上，企业承担的金额较小，不会自动减少这笔事故对未来强度的激发。正文 §4 另行讨论购买市场保险、固定自留率和期末返还；这才对应前一篇的保险合同。当前篇的频率乘子作用于整个基准强度，涵盖前一篇两项乘子相同的情形。[Self-Protection and Self-Insurance for General Risk Models via a BSDEs Approach，SICON 64(5), 3726–3750，§§2、3.1(ii)、4](https://doi.org/10.1137/25M178242X)

一般结果允许决策者看到索赔之外的信息。相应地，BSDE 的解除了价值 <span markdown="0">\(W\)</span> 和索赔跳项 <span markdown="0">\(\Theta(t,z)\)</span>，还含与补偿索赔测度正交的鞅 <span markdown="0">\(M\)</span>，可以容纳外部冲击等信息带来的价值更新。定理 3.5 验证候选解，定理 3.6 处理带随机 Lipschitz 系数的方程，定理 3.8 给出价值及两种努力的逐时选择。这里的 BSDE 描述**价值过程**。在随机最大值原理中，伴随 BSDE 描述状态变分对目标的边际影响，两者回答的问题不同。[SICON 2026，式 (3.9)、(3.16)–(3.18)](https://doi.org/10.1137/25M178242X) · [Confortola 与 Fuhrman，标记点过程控制的 BSDE 方法](https://doi.org/10.1137/120902835)

什么时候可以跳过 BSDE，直接算努力？命题 5.1 要求基准强度为 Markov 因子 <span markdown="0">\(Y\)</span> 的函数，且 <span markdown="0">\(Y\)</span> 与索赔没有共同跳时。一次索赔后，未来风险因子停在同一位置，由此可将续期价值因子约去。常强度和文中的纯外部激发 Cox 例子满足这种结构。真正自激时，同一次索赔既减少财富，又使强度从 <span markdown="0">\(\lambda\)</span> 变成 <span markdown="0">\(\lambda+\ell(z)\)</span>；价值函数要在跳后新位置取值。这正是把显式 Cox 策略用于 Hawkes 时缺失的一项。[SICON 2026，命题 5.1、式 (5.1)–(5.3)](https://doi.org/10.1137/25M178242X)

## 同一类风险，对应哪些不同的金融保险问题？

<div markdown="1" style="max-width: 100%; overflow-x: auto;" role="region" aria-label="Hawkes 金融保险问题与研究方法" tabindex="0">

| 论文与场景 | 决策、方法和结果 |
|---|---|
| Brachetta、Callegaro、Ceci、Sgarra，*Finance and Stochastics* 2024 | 保险人只观察累计索赔，外部激发隐藏。再保险改变净赔款和保费。先用 Kushner–Stratonovich 和 Zakai 方程描述滤波，再在观察滤过下用跳 BSDE 刻画指数效用最优分保。难点是从理赔记录推断潜在强度。[原文，§§3–6](https://doi.org/10.1007/s00780-023-00523-z) |
| Ceci、Cretarola，*Quantitative Finance* 2026 | 完全信息下选择再保险，原始索赔机制给定。HJB 验证与跳 BSDE 两条路线相互对照。在期望值保费、价值因子对强度单调等条件下，比例合同在自激情形的最优自留率不高于相应 Cox 对照。[原文，命题 6.1、7.1–7.2](https://doi.org/10.1080/14697688.2025.2488450) |
| Cao、Landriault、Li，*Insurance: Mathematics and Economics* 2020；Santacroce、Trivellato，*Decisions in Economics and Finance* 2025 | 两文在给定动态传染索赔下联合选择投资与再保险，以扩展 HJB 求时间一致的均值–方差均衡。前者得到超赔型安排，后者研究超过门槛后按比例分保并给出显式均衡。均衡准则和允许的合同都会改变比较结论。[Cao 等](https://doi.org/10.1016/j.insmatheco.2020.04.013) · [Santacroce 与 Trivellato](https://doi.org/10.1007/s10203-024-00475-9) |
| Aubert、Chevalier、Ly Vath，*Applied Mathematics & Optimization* 2026 | 控制分红与注资，索赔强度随索赔历史演化。作者将价值刻画为 HJB 变分不等式的唯一黏性解，推导决定是否注资的阈值，并用有限差分和 Howard 策略迭代建立数值基准。[期刊版](https://doi.org/10.1007/s00245-026-10464-6) · [作者稿](https://arxiv.org/abs/2511.19701) |
| Aït-Sahalia、Hurd，*Journal of Financial Econometrics* 2016；Shen、Zou，*SIAM Journal on Financial Mathematics* 2022 | 小投资者面对资产之间相互激发的跳跃。前者研究消费和投资的期望效用，对数效用下得到显式组合；后者研究均值–方差组合，以最大值原理、BSDE 和线性二次方法，将有效策略与有效前沿表示到一条非局部方程。持仓改变财富暴露。[Aït-Sahalia 与 Hurd](https://doi.org/10.1093/jjfinec/nbv024) · [Shen 与 Zou](https://doi.org/10.1137/20M1320560) |
| Callegaro、Di Tella、Ongarato、Sgarra，*Mathematics of Operations Research* 2026 | 在给定自激跳跃的市场中，组合动态持仓与静态期权以最小化剩余对冲误差的方差，应用于方差互换。同为上述合作群体的工作，问题已经从预防出险变成用可交易工具覆盖风险。[原文](https://doi.org/10.1287/moor.2024.0804) |
| Jusselin，*SIAM Journal on Financial Mathematics* 2021 | 做市商的报价直接改变买卖两侧的成交强度，成交历史又通过 Hawkes 核影响后续订单。作者用 HJB 黏性解刻画最优报价，并用指数核之和近似一般记忆核。这是金融市场中与保险预防相对应的控强度问题。[期刊版](https://doi.org/10.1137/20M1376054) · [作者稿](https://arxiv.org/abs/2003.05958) |

</div>

## 一条错误的 Poisson 等式怎样传到两篇 SICON？

起点可以精确定位到 2024 年 *Finance and Stochastics* 第 487 页 Lemma A.1。将其写成单位强度、期限为 1 的特例，文章对可预测的 <span markdown="0">\(b\)</span> 使用了下面的等式。取有界、非负的 <span markdown="0">\(b_t=(\log 2)\mathbf 1_{\{N_{t-}=0\}}\)</span> 就能检验它。[FS 2024，附录 A、B](https://link.springer.com/article/10.1007/s00780-023-00523-z)

<div class="study-equation" markdown="0">
\[
\mathbb E\exp\!\left(\int_0^1 b_t\,dN_t\right)
\ \overset{?}{=}\
\mathbb E\exp\!\left(\int_0^1(e^{b_t}-1)\,dt\right).
\]
</div>

记 <span markdown="0">\(\tau\)</span> 为首跳时刻。左边在首跳发生时得到因子 2，以后都乘 1，因此等于 <span markdown="0">\(2-e^{-1}\)</span>。右边的指数是 <span markdown="0">\(\tau\wedge1\)</span>，所以右边等于 <span markdown="0">\(\int_0^1 e^t e^{-t}dt+e\,e^{-1}=2\)</span>。两个数都有限，等号却不成立。可预测性保证跳前就知道 <span markdown="0">\(b_t\)</span>；它并未消除 <span markdown="0">\(b\)</span> 对过去跳跃的依赖。正确的补偿指数将两项放在**同一个**指数内。即使该随机指数是真鞅、期望为 1，也不能把期望拆成上述等式。

被这个错误支撑的“所有正阶指数矩”本身也有反例。取原始索赔额恒为 1、自激幅度恒为 <span markdown="0">\(j>0\)</span>，外部冲击也取正的常数标记，并保留正的外部到达率。记 <span markdown="0">\(I_T=\int_0^T\lambda_sds\)</span>。在固定区间 <span markdown="0">\([0,T]\)</span>，每笔已有索赔对当前强度至少贡献 <span markdown="0">\(k=je^{-\alpha T}\)</span>，所以 <span markdown="0">\(\lambda_{t-}\ge c(1+N_{t-})\)</span>，其中 <span markdown="0">\(c=\min\{\lambda_0,\bar\lambda,k\}>0\)</span>。用同一 Poisson 随机测度构造，<span markdown="0">\(N\)</span> 支配出生率为 <span markdown="0">\(c(n+1)\)</span>、从零起步的纯生过程 <span markdown="0">\(Y\)</span>。<span markdown="0">\(Y_s+1\)</span> 服从成功参数为 <span markdown="0">\(e^{-cs}\)</span> 的几何分布，故 <span markdown="0">\(N_s\)</span> 在足够大的正指数下矩发散。再由 <span markdown="0">\(I_T\ge k(T/2)N_{T/2}\)</span>，积分强度也有发散的正指数矩。即使选择 <span markdown="0">\(j<\alpha\)</span> 使自激部分次临界，这个有限期限反例仍然成立。单笔损失有界控制不了短时间内一连串损失的尾部。

<div markdown="1" style="max-width: 100%; overflow-x: auto;" role="region" aria-label="指数矩推导涉及的论文与结论" tabindex="0">

| 论文中的具体位置 | 反例影响到哪一步 |
|---|---|
| FS 2024，Lemma A.1、A.2，Lemma B.1、4.6 | A.1 的随机被积函数等式错误。B.1 用它处理含 <span markdown="0">\(\log\lambda_{s-}\)</span> 的被积函数，进而声称跳数、积分强度等拥有所有正阶指数矩；累计损失估计及下游加权 BSDE 证明也使用这条链。[原文](https://doi.org/10.1007/s00780-023-00523-z) |
| SICON 2025，Proposition 1(i)，pp. 3997–3998 | 仅从单次标记有所有指数矩推出 <span markdown="0">\(J_T\)</span> 与 <span markdown="0">\(I_T\)</span> 有所有指数矩，证明直接引用 FS 的 Lemma 4.6、B.1。常数标记已反驳这一命题的普遍表述。随后关于努力可容许性、验证与 BSDE 存在性的估计，需按实际用到的阶数重验。[原文](https://doi.org/10.1137/24M1699413) |
| QF 2026，Proposition 3.4(a) | 证明直接引用同一对 FS 引理。即使选有界确定性再保险保费，使额外保费矩条件成立，正的常数自激幅度仍给出上述反例。具体合同和比较定理的适用范围要结合它们各自的条件判断。[原文](https://doi.org/10.1080/14697688.2025.2488450) |
| SICON 2026，§3.1(ii)，p. 3739，式 (3.18) 之后 | 从标记矩验证动态传染例子的式 (3.14) 时，明确引用 SICON 2025 和 FS 2024。这个推论同样失败。一般定理 3.6、3.8 的表述则**直接假设过程矩**；上述反例说明某些 Hawkes 模型不满足其条件。[原文](https://doi.org/10.1137/25M178242X) |

</div>

2026 年的文章还给出了一条实际可走的路。Remarks 3.7、3.9 允许把全阶条件换成 (3.8) 和 (3.15) 的指定阶数。其中包括 <span markdown="0">\(\mathbb E^0 e^{4\eta e^{rT}J_T}<\infty\)</span> 和 <span markdown="0">\(\mathbb E^0 e^{8\widehat\beta I_T}<\infty\)</span>，<span markdown="0">\(\widehat\beta\)</span> 要满足附录 (A.4)；(3.8) 还要求 <span markdown="0">\(\mathbb E^0 e^{4I_T}\)</span> 和 <span markdown="0">\(\mathbb E^0\int_0^T(\lambda^0_t)^2dt\)</span> 有限。是否适用由期限、风险厌恶、激发幅度和这组具体指数共同决定。以上判断来自已发表公式与反例；截至 2026 年 12 月 10 日，检索所及未见这条矩论证的正式勘误。[SICON 2026，pp. 3734、3737–3739 及附录 A](https://doi.org/10.1137/25M178242X)

### 策略的符号还有两处值得核对

**2025 年，索赔跳变一定使价值过程向上吗？** 附录 B 第 4014 页在 (B.1) 中取 <span markdown="0">\(S_k=T_n-1/k\)</span> 应用可选抽样。<span markdown="0">\(T_n\)</span> 是第 <span markdown="0">\(n\)</span> 次索赔时刻，在文中的自然滤过下，判断 <span markdown="0">\(S_k\le s\)</span> 需要知道第 <span markdown="0">\(n\)</span> 次索赔是否在 <span markdown="0">\(s+1/k\)</span> 前到来。因此 <span markdown="0">\(S_k\)</span> 一般并非停时，此步骤不能推出命题 5 所需的索赔跳项平均值非负。还可直接看原文允许的一个边界合同：全保险，努力乘子均为 1，成本严格递增，期末在“至少一次索赔”时给付有界返还 <span markdown="0">\(C>0\)</span>（取 <span markdown="0">\(0\lt C\le\Pi(0)e^{rT}\)</span>，属于合同允许的范围）。零努力最优，价值鞅为 <span markdown="0">\(\mathbb E[e^{-\eta C\mathbf1_{\{N_T\ge1\}}}\mid\mathcal F_t]\)</span>。首跳前仍有正概率直到期末也不出险，首跳后返还已经确定，因此价值鞅向下跳。这个合同的激励方向与通常的无赔款奖励相反，却说明若要从经济直觉推出跳项符号，返还规则需要相应的限制。[SICON 2025，§2、命题 5、附录 B](https://doi.org/10.1137/24M1699413)

**2026 年，两种预防努力是互补还是替代？** 在 §5 无共同跳跃的模型中，取 <span markdown="0">\(\gamma_2(b)=1-b\)</span>，令 <span markdown="0">\(k=\eta e^{r(T-t)}\)</span>、<span markdown="0">\(\Gamma\)</span> 为当期基准强度。式 (5.1) 中的损失项是 <span markdown="0">\(\Gamma\gamma_1(a)\int(e^{k(1-b)z}-1)F(dz)\)</span>。对 <span markdown="0">\(b\)</span> 求导，正确的损失项导数是 <span markdown="0">\(-k\Gamma\gamma_1(a)\int z e^{k(1-b)z}F(dz)\)</span>，命题 5.6 第二个一阶条件的被积函数多保留了一个 <span markdown="0">\(-1\)</span>。再看经济含义：当 <span markdown="0">\(\gamma'_1<0\)</span> 时，最小化目标 <span markdown="0">\(\psi\)</span> 的交叉偏导 <span markdown="0">\(\psi_{ab}>0\)</span>。固定风险状态，若关于 <span markdown="0">\(a\)</span> 的最优反应在内点且 <span markdown="0">\(\psi_{aa}>0\)</span>，其最佳反应满足

<div class="study-equation" markdown="0">
\[
\frac{da^*}{db}=-\frac{\psi_{ab}}{\psi_{aa}}\lt 0.
\]
</div>

减损越有效，额外预防一次事故的收益越小。Remark 5.8 自己也算出了递减的最优反应，随后对“多投一项会使另一项的最优投入增加”的文字解释与该导数相反。这个比较固定了风险状态，不能据它判断事故风险上升时两项投入会不会同时增加。[SICON 2026，pp. 3745–3747](https://doi.org/10.1137/25M178242X)

<details markdown="1">
<summary>技术附记：命题 5.6 的逐点严格凸性也有边界例外</summary>

命题 5.6 的证明最后得到 Hessian 行列式非负，但等号确实可以取到。在 <span markdown="0">\(t=T\)</span> 取 <span markdown="0">\(\eta=\Gamma=\Lambda=Z=1\)</span>，控制范围为 <span markdown="0">\([0,3/4]^2\)</span>，令 <span markdown="0">\(d=e^{1/2}\)</span>，取 <span markdown="0">\(\gamma_1(a)=e^{-a}\)</span>、<span markdown="0">\(c_1(a)=e^{-a}-1+da\)</span>、<span markdown="0">\(c_2(b)=db\)</span>。成本递增，式 (5.13)、(5.14) 均取等号。将这些函数代入 (5.1)，得到 <span markdown="0">\(\psi(a,b)=e^{1-a-b}+d(a+b)-1\)</span>，因此 <span markdown="0">\(a+b=1/2\)</span> 上的每个可行点都是极小点。这个例子限定了命题所称“每个时点都严格凸”的范围。只在终点构造的并列极小值，尚不足以判断按时间几乎处处识别的动态策略是否唯一。[SICON 2026，命题 5.6](https://doi.org/10.1137/25M178242X)

</details>

## 三个可以进一步做成论文的问题

**一、哪些保险参数能让有限阶的验证定理真正用起来？** 这是离现有两篇 SICON 最近的一步。以上述动态传染模型为起点，令 <span markdown="0">\(Z\)</span> 为单笔索赔，<span markdown="0">\(\ell(Z)\)</span> 为同一笔索赔的激发量，<span markdown="0">\(Y\)</span> 为独立外部冲击的标记、到达率为 <span markdown="0">\(\rho\)</span>。在参考测度和共同指数衰减率 <span markdown="0">\(\alpha\)</span> 下，联合变换 <span markdown="0">\(\mathbb E^0 e^{pJ_T+qI_T}\)</span> 的仿射系数满足

<div class="study-equation" markdown="0">
\[
\begin{aligned}
 B' &= q-\alpha B+\mathbb E[e^{pZ+B\ell(Z)}]-1,\\
 A' &= \alpha\bar\lambda B+\rho\big(\mathbb E[e^{BY}]-1\big),
 \qquad A(0)=B(0)=0 .
\end{aligned}
\]
</div>

在变换有限的区域内，期望等于 <span markdown="0">\(\exp(A(T)+B(T)\lambda_0)\)</span>。把 (3.8)、(3.15) 和终值估计需要的 <span markdown="0">\((p,q)\)</span> 逐项代入，检查标记变换与方程在 <span markdown="0">\([0,T]\)</span> 的生存期，就能给出风险厌恶、期限与激发大小可计算的适用范围。再在这个范围内完成密度真鞅、最优选择器可容许以及验证所需的估计。值得研究的是能把**控制定理**推到多大的参数域；仿射变换本身已有成熟理论，而且某个充分估计失效，并不能判定最优值发散。[Keller-Ressel 与 Mayerhofer，仿射过程的指数矩](https://doi.org/10.1214/14-AAP1009) · [SICON 2026，Remark 3.7](https://doi.org/10.1137/25M178242X)

**二、如果减损措施还能阻断下一轮事故，两种投入仍然替代吗？** 考虑企业间可传导的设备故障。设本次物理损害为 <span markdown="0">\(s(b,z)\)</span>，并让下一刻强度增加 <span markdown="0">\(h(b,z)=\ell(s(b,z))\)</span>。例如，更快隔离故障既减轻现场损失，又减少故障传播。若只是会计上的再保险分摊，则仍应使用原始损失驱动激发。两种机制可放在同一个指数核模型中比较。记 <span markdown="0">\(v(t,\lambda)\)</span> 为抽去财富指数因子的续期价值，受控跳算子会含有

<div class="study-equation" markdown="0">
\[
\gamma_1(a)\lambda\int\!
 \left[e^{k s(b,z)}v(t,\lambda+h(b,z))-v(t,\lambda)\right]F(dz).
\]
</div>

取 <span markdown="0">\(h\)</span> 与 <span markdown="0">\(b\)</span> 无关，可作为基准；取 <span markdown="0">\(h\)</span> 随 <span markdown="0">\(b\)</span> 下降，就多出减损对未来事故簇的收益。可以先在一维、常数原始标记下建立 HJB 验证，再研究最优投入的边界、内点以及替代关系能否随强度改变。指数核使强度成为有限维状态；一般记忆核需要额外的历史状态或经验证的近似。[SICON 2026，式 (3.18)、命题 5.1](https://doi.org/10.1137/25M178242X) · [Hainaut，一般记忆核的索赔变换](https://doi.org/10.1016/j.insmatheco.2021.08.013)

**三、保险人只能看到索赔时，怎样判断“风险下降”是环境改善还是预防奏效？** 2024 年的再保险模型已经有隐藏外部冲击及滤波；2025 年的动态预防模型让决策者同时看到索赔与外部冲击。把这两种设定接在一起，先令投保人知道自己的努力，只能观察有标记的索赔。若两种强度成分对努力反应不同，观察强度为 <span markdown="0">\(\gamma_1(e_t)\widehat\lambda^1_{t-}+\gamma_2(e_t)\widehat\lambda^2_{t-}\)</span>，帽号表示受控概率律下、给定可见历史的估计。今天少出一次险，既改变财富，也改变明天对隐藏风险的判断。第一步是推导带控制的滤波更新，第二步是用后验分布作为状态刻画价值，最后可以比较“看得见外部冲击”与“只能看索赔”的信息价值。若保险人还看不到投保人的努力，又要加入激励相容约束，那是另一个合同设计问题。[FS 2024，§3](https://doi.org/10.1007/s00780-023-00523-z) · [SICON 2025，式 (2.9) 与 §3 的信息结构](https://doi.org/10.1137/24M1699413)

若从现有 Hawkes 最大值原理与二次对冲研究接入，第一步最具体：先明确原模型中持仓只改变财富对跳跃的暴露，然后再让预防努力进入索赔补偿子。在同一参考测度下做变分时，除了财富变分，还会出现受控似然的变分。用两篇 SICON 的指数效用特例核对得到的最优性条件，再考虑受约束的均方目标，便能清楚交代现有价值 BSDE 和拟发展的伴随方程各自解决了什么问题。[Shen 与 Zou](https://doi.org/10.1137/20M1320560) · [SICON 2025](https://doi.org/10.1137/24M1699413)
