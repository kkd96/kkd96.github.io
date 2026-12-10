---
title: "线性耦合 FBSDE 什么时候有解？从两个反例到正倒向随机 LQ 控制"
date: 2026-12-09 00:00:00 -0700
lang: zh-CN
permalink: /blog/linear-fbsde-solvability-and-fbslq/
categories: [blog]
excerpt: "从临界期限和扩散退化两个反例，推导线性 FBSDE 的短时、单调性与矩阵解耦条件，再看理性预期和领导者问题里，预承诺最优控制与时间一致均衡各自解决什么。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

把期限从半年改成一年，一个所有系数都是常数的线性方程，就能从唯一可解变成无解。有趣的是，再把期限延长，它又可能有唯一解。要理解这件事，得先看方程的两端各给了什么。前向状态 <span markdown="0">\(X\)</span> 从今天的初值出发，倒向变量 <span markdown="0">\(Y\)</span> 在到期时要与 <span markdown="0">\(X_T\)</span> 相符，而 <span markdown="0">\(Y\)</span> 和它的噪声系数 <span markdown="0">\(Z\)</span> 又可能改变 <span markdown="0">\(X\)</span> 的运动。存在性要求今天的选择和将来的约束能同时兑现。

## 一个算得完的例子：为什么期限恰好为一时会失解？

全文在布朗运动的自然增广滤过下讨论平方可积适应解。先看这个一维系统

<div class="study-equation">
\[
dX_s=Y_s\,ds,\qquad dY_s=Z_s\,dW_s,\qquad X_0=x,\quad Y_T=X_T.
\]
</div>

<span markdown="0">\(Y\)</span> 是平方可积鞅。时刻 <span markdown="0">\(s\)</span> 已经知道 <span markdown="0">\(X_s\)</span>，而对每个 <span markdown="0">\(r\ge s\)</span> 都有 <span markdown="0">\(\mathbb E_sY_r=Y_s\)</span>。对终端条件取条件期望，立即得到

<div class="study-equation">
\[
Y_s=\mathbb E_sX_T=X_s+(T-s)Y_s,\qquad (1-T+s)Y_s=X_s.
\]
</div>

**当 <span markdown="0">\(T=1\)</span> 时，初始条件变成 <span markdown="0">\(0\cdot Y_0=x\)</span>。** 若 <span markdown="0">\(x\ne0\)</span>，没有平方可积适应解。若 <span markdown="0">\(x=0\)</span>，任取常数 <span markdown="0">\(c\)</span>，就有解 <span markdown="0">\((X_s,Y_s,Z_s)=(cs,c,0)\)</span>。同一方程仅改变初值，就从无解转为无穷多解。[Hu、Ren 与 Touzi 转述的 Fromm–Imkeller 例子](https://doi.org/10.3934/naco.2022010)

**当 <span markdown="0">\(T\ne1\)</span> 时，从时刻零出发反而总有唯一解。** 对上面的恒等式取微分得 <span markdown="0">\((1-T+s)Z_s=0\)</span>。因子至多在一个时刻为零，所以 <span markdown="0">\(Z=0\)</span> 几乎处处，<span markdown="0">\(Y_s=x/(1-T)\)</span>，<span markdown="0">\(X_s=x+sY_s\)</span>。特别取 <span markdown="0">\(T=2\)</span>，所有这些轨道在 <span markdown="0">\(s=1\)</span> 都经过 <span markdown="0">\(X_1=0\)</span>，但 <span markdown="0">\(Y_1=-x\)</span> 仍记得原来的初值。于是“从零时刻给定 <span markdown="0">\(x\)</span> 有唯一轨道”与“在每个时刻可以从任意状态重启，并由当前 <span markdown="0">\(X_s\)</span> 唯一恢复 <span markdown="0">\(Y_s\)</span>”有不同答案。这里的解耦斜率 <span markdown="0">\(1/(1-T+s)\)</span> 恰好在轨道交汇处发散。

这种两端不相容的现象在 Antonelli 的早期反例中已经出现。以线性振子 <span markdown="0">\(dX=Y\,dt,\ dY=-X\,dt+Z\,dW\)</span> 为例，若指定 <span markdown="0">\(Y_T=0\)</span>，对方程取期望后解一个常系数 ODE，得到 <span markdown="0">\(Y_0\cos T=x\sin T\)</span>。在 <span markdown="0">\(T=\pi/2\)</span>、<span markdown="0">\(x\ne0\)</span> 时，即使允许 <span markdown="0">\(Z\)</span> 随机变化，均值也无法满足边界条件。[Antonelli（1993），第 3 节例 2 的振子模型](https://doi.org/10.1214/aoap/1177005363)

## 线性耦合系统有哪些可检查的条件？

把一般有限维模型写成下面的形式。为看清矩阵乘法，始终用一维 <span markdown="0">\(W\)</span>。<span markdown="0">\(X\)</span> 和 <span markdown="0">\(Y\)</span> 可以有不同维数，<span markdown="0">\(Z\)</span> 与 <span markdown="0">\(Y\)</span> 同维。

<div class="study-equation">
\[
\begin{aligned}
dX_s &amp;= (A_1X_s+B_1Y_s+C_1Z_s+b_0)\,ds\\
     &amp;\quad +(A_2X_s+B_2Y_s+C_2Z_s+\sigma_0)\,dW_s,\\
-dY_s&amp;=(A_3X_s+B_3Y_s+C_3Z_s+f_0)\,ds-Z_s\,dW_s,\\
X_t&amp;=\xi,\qquad Y_T=H X_T+\eta .
\end{aligned}
\]
</div>

这里省略了系数的时间下标。通常取有界系数、平方可积的输入和边界数据，漂移和扩散系数对当前信息适应。所求的解满足 <span markdown="0">\(\mathbb E[\sup_{t\le s\le T}(|X_s|^2+|Y_s|^2)+\int_t^T|Z_s|^2ds]&lt;\infty\)</span>。说“适定”还要求唯一性和对数据的稳定估计。读定理时要特别留意估计允许扰动哪些数据，以及常数是否对起点一致。

### 短时域与小耦合

先看前向方程不含 <span markdown="0">\(Y,Z\)</span> 的情形。可以先解 <span markdown="0">\(X\)</span>，把 <span markdown="0">\(X\)</span> 及 <span markdown="0">\(HX_T+\eta\)</span> 代入线性 BSDE 再求 <span markdown="0">\((Y,Z)\)</span>，任意给定的有限期限都可以。出现反向耦合后，一种做法是暂时猜一个倒向过程，解一次前向、一次倒向，再看这次更新是否缩小了两次猜测的距离。

漂移经过时间积分，缩短区间有助于压缩。扩散中若含 <span markdown="0">\(Z\)</span>，还要考虑终端条件将噪声送回前向方程的强度。在 Ma、Wu、Zhang 与 Zhang 的标量框架中，设 <span markdown="0">\(L_{\sigma,z}\)</span> 是前向扩散关于 <span markdown="0">\(z\)</span> 的 Lipschitz 常数，<span markdown="0">\(L_g\)</span> 是终端函数关于 <span markdown="0">\(x\)</span> 的 Lipschitz 常数。在文中的 Lipschitz 和可积条件下，若 <span markdown="0">\(L_{\sigma,z}L_g&lt;1\)</span>，则存在 <span markdown="0">\(\delta&gt;0\)</span>，在长度不超过 <span markdown="0">\(\delta\)</span> 的区间上存在唯一平方可积适应解。上式标量模型可取 <span markdown="0">\(L_{\sigma,z}=\|C_2\|_\infty\)</span>、<span markdown="0">\(L_g=\|H\|_\infty\)</span>。这是足够条件，下文的扩散反例还能精确算出它与必要条件的距离。[Ma、Wu、Zhang 与 Zhang（2015），定理 6.1](https://arxiv.org/pdf/1110.4658)

### 任意有限时域上的单调性

这里给出 Peng–Wu 定理的一个容易直接验算的特例。设 <span markdown="0">\(X,Y\)</span> 同维，把前向漂移、前向扩散和倒向生成元分别记作 <span markdown="0">\(b,\sigma,f\)</span>。在上面的符号下，映射 <span markdown="0">\((x,y,z)\mapsto(-f,b,\sigma)\)</span> 的线性部分为

<div class="study-equation">
\[
M=\begin{pmatrix}
-A_3&amp;-B_3&amp;-C_3\\
 A_1&amp; B_1&amp; C_1\\
 A_2&amp; B_2&amp; C_2
\end{pmatrix}.
\]
</div>

若存在常数 <span markdown="0">\(\varepsilon&gt;0\)</span>，使 <span markdown="0">\((M+M^\top)/2\preceq-\varepsilon I\)</span> 几乎处处成立，并且 <span markdown="0">\((H+H^\top)/2\succeq0\)</span>，则在通常的有界性和平方可积假设下，每个给定的有限 <span markdown="0">\(T\)</span> 上有唯一适应解。这个符号可由 Itô 公式记住。对两组同数据解之差，<span markdown="0">\(\mathbb E\langle\Delta X_T,\Delta Y_T\rangle\)</span> 在终端非负，却等于一个至多为 <span markdown="0">\(-\varepsilon\mathbb E\int_t^T(|\Delta X|^2+|\Delta Y|^2+|\Delta Z|^2)\,ds\)</span> 的量，所以差必为零。存在性还要用延拓法，把一个已知可解的系统连续变形到目标系统。原定理允许较弱的分项强制性，并用满秩配对矩阵处理维数不同的情形。[Peng 与 Wu（1999），定理 2.6](https://doi.org/10.1137/S0363012996313549)

### 确定系数时，沿终端反推一个矩阵

对齐次系统，设系数确定且连续，令 <span markdown="0">\(Y_s=P(s)X_s\)</span>。直接比较两边的扩散项。若 <span markdown="0">\(I-P C_2\)</span> 可逆，就有 <span markdown="0">\(Z_s=D(s)X_s\)</span>，而 <span markdown="0">\(P,D\)</span> 满足

<div class="study-equation">
\[
\begin{aligned}
D&amp;=(I-PC_2)^{-1}P(A_2+B_2P),\\
-\dot P&amp;=A_3+B_3P+C_3D+P(A_1+B_1P+C_1D),\qquad P(T)=H .
\end{aligned}
\]
</div>

这给出了一个构造性充分判据：将矩阵方程从 <span markdown="0">\(T\)</span> 积分回起点，若方程有覆盖整个闭区间的解 <span markdown="0">\(P\)</span>，且 <span markdown="0">\(I-PC_2\)</span> 在其上始终可逆、逆有界，就能先解关于 <span markdown="0">\(X\)</span> 的线性 SDE，再恢复 <span markdown="0">\(Y,Z\)</span>。唯一性可对任一候选解考察残差 <span markdown="0">\(Y-PX\)</span>，其满足零终值的线性 BSDE；有加性输入时，同一残差方程带已知的非齐次项。这里 <span markdown="0">\(P\)</span> 的大小是 <span markdown="0">\(\dim Y\times\dim X\)</span>。它描述**状态方程**怎样解耦，即使模型里完全没有成本函数也会出现。[Yong（1999），线性方程、可达性与矩形 Riccati 方程](https://doi.org/10.1007/s002459900100)

例如 <span markdown="0">\(dX=-Y\,ds+dW,\ -dY=X\,ds-Z\,dW,\ Y_T=0\)</span>。代入 <span markdown="0">\(Y=PX\)</span> 得 <span markdown="0">\(\dot P=P^2-1\)</span>、<span markdown="0">\(P(T)=0\)</span>，所以 <span markdown="0">\(P(s)=\tanh(T-s)\)</span>、<span markdown="0">\(Z_s=P(s)\)</span>。无论期限多长，都有 <span markdown="0">\(0\le P(s)&lt;1\)</span>。这给出一类长时域解，也说明前面展示的严格负定矩阵条件可以比某个具体模型真正需要的条件强。

### 从确定系数到随机系数，已有结果到哪一步？

Ma、Protter 与 Yong 的四步法在确定的 Markov 模型下，通过解耦函数对应的拟线性 PDE 构造解，经典结果使用光滑性、前向扩散非退化等条件。Yong 后来对一类线性系统给出可解的可达性充要条件。换成随机系数，解耦矩阵本身可能有鞅项，普通矩阵 ODE 随之变成矩阵值倒向随机 Riccati 方程；Yong 在若干结构下给出了可解性结论。[Ma、Protter 与 Yong（1994）](https://doi.org/10.1007/BF01192258) · [Yong（1999）](https://doi.org/10.1007/s002459900100) · [Yong（2006）](https://doi.org/10.1007/s00440-005-0452-5)

另一条路线直接估计解耦场的空间斜率。Ma 等用特征 BSDE 和上下界 ODE 控制斜率，将短区间解拼接起来，在若干标量常系数情形还能精确判别相关 ODE 的全时域有界性。Hu、Ren 与 Touzi 把这一思路推广到路径依赖的多维系统。对某些线性系统，Liu、Wu 与 Zhang 用可逆变换降低耦合程度，使原坐标下难以检查的方程可以从等价系统求解。读到“全局”二字时，值得看清作者控制的是哪一个量：期限可以任意长，背后仍有单调性、斜率界或具体系数结构作保证。[Ma 等（2015）](https://doi.org/10.1214/14-AAP1046) · [Hu、Ren 与 Touzi](https://doi.org/10.3934/naco.2022010) · [Liu、Wu 与 Zhang（2022）](https://doi.org/10.1051/cocv/2022073)

## 扩散里的一个系数，为什么能让任意短时域都失效？

回到 Ma 等的一个标量例子，并给终端值加上一个可观察的随机扰动。设 <span markdown="0">\(a\)</span> 为常数，<span markdown="0">\(\eta\)</span> 平方可积，

<div class="study-equation">
\[
dX_s=a Z_s\,dW_s,\qquad dY_s=Z_s\,dW_s,\qquad X_0=x,\quad Y_T=X_T+\eta .
\]
</div>

把扰动写成布朗鞅表示 <span markdown="0">\(\eta=\mathbb E\eta+\int_0^T k_s\,dW_s\)</span>，比较终端等式两侧的常数与鞅被积过程，问题就化为

<div class="study-equation">
\[
Y_0=x+\mathbb E\eta,\qquad (1-a)Z_s=k_s .
\]
</div>

- 当 <span markdown="0">\(a\ne1\)</span> 时，每个这样的扰动都有唯一解。特别取 <span markdown="0">\(a=2\)</span>，前面的 Lipschitz 乘积小于一的条件已经失效，方程却对每个有限期限都适定。
- 当 <span markdown="0">\(a=1\)</span> 且 <span markdown="0">\(\eta=0\)</span> 时，任何平方可积的 <span markdown="0">\(Z\)</span> 都给出一个解，<span markdown="0">\(Y=X=x+\int_0^\cdot Z_s\,dW_s\)</span>。
- 当 <span markdown="0">\(a=1\)</span> 且 <span markdown="0">\(\eta=W_T\)</span> 时，方程要求 <span markdown="0">\(0=1\)</span>，任意 <span markdown="0">\(T&gt;0\)</span> 都无解。取 <span markdown="0">\(a\)</span> 接近 <span markdown="0">\(1\)</span>，同一扰动又给出 <span markdown="0">\(\|Z\|_{L^2}=\sqrt{T}/|1-a|\)</span>。所以即使暂时还有唯一解，稳定性常数也可能很大。

第一个例子里，两端数据只在特殊期限碰撞。这里，障碍出现在比较**同一瞬间**的噪声系数时。矩阵推导中的 <span markdown="0">\(I-PC_2\)</span> 就是标量因子 <span markdown="0">\(1-a\)</span> 的对应物。[Ma 等（2015），式 (1.2)；上式为其带终端扰动的直接计算](https://arxiv.org/pdf/1110.4658)

## FBSLQ 多了哪一个问题？

在上述状态方程里让控制 <span markdown="0">\(u\)</span> 线性进入漂移、扩散或倒向生成元，再给轨道和控制指定二次成本，就得到正倒向随机线性二次控制问题（FBSLQ）。以没有交叉项的成本为例，记 <span markdown="0">\(|v|_Q^2=v^\top Qv\)</span>，控制者在起点 <span markdown="0">\(t\)</span> 最小化

<div class="study-equation">
\[
J_t(u)=\frac12\,\mathbb E_t\!\left[
 |X_T|_{G_1}^2+|Y_t|_{G_2}^2+
 \int_t^T\bigl(|X_s|_Q^2+|Y_s|_M^2+|Z_s|_N^2+|u_s|_R^2\bigr)\,ds\right].
\]
</div>

固定起点并取无条件期望来看，若控制到状态是有界仿射映射，各成本权重有界，状态权重半正定且 <span markdown="0">\(R\succeq\delta I\)</span>，代价在平方可积控制空间上是连续、一致凸的二次泛函，从而有唯一最优控制。可这还没有给出投资人或决策者在时刻 <span markdown="0">\(s\)</span> 依据什么量来实施它。最优性条件会为倒向状态再引入一个**正向伴随**，为前向状态引入倒向伴随。要把这个增广系统化为反馈规律，所解的 Riccati 方程已经包含成本权重，与前面仅由状态系数算出的 <span markdown="0">\(P\)</span> 是不同的方程。[Hu、Ji 与 Xue（2023），第 2–4 节](https://doi.org/10.1287/moor.2022.1319)

这也解释了文献中容易混淆的三种情形。普通前向 LQ 的状态只含 <span markdown="0">\(X\)</span>，它的最优性系统才出现 FBSDE。倒向 LQ 从给定随机终值出发，受控状态本身是 BSDE。完全耦合 FBSLQ 则在**给定一个控制之后**仍需同时解前向和倒向状态。Hu、Ji 与 Xue 的例 5.1 和例 5.2 展示了前两类问题怎样嵌入其框架。[Lim 与 Zhou（2001），倒向 LQ](https://doi.org/10.1137/S0363012900374737) · [Hu、Ji 与 Xue，例 5.1–5.2](https://doi.org/10.1287/moor.2022.1319)

### 理性预期和领导者问题中，倒向状态代表什么？

**汇率干预中的预期。** 央行今天的干预会改变汇率基本面的演化，而今天的汇率又取决于市场对未来的预期。Hu、Ji 与 Xue 的例 2.1 用 Dornbusch 汇率超调模型说明了这层联系：国内价格水平是前向变量，汇率满足倒向方程，货币供给是政策变量。在文中的单调性、可解性等假设下，他们用解耦和配方处理预承诺最优控制，给出了增广表示和终端罚近似，也讨论控制权重不定的情形。定理 3.1 的反馈公式要求相应方程有解、初端矩阵可逆，且扩散消元矩阵的逆有界，定理 4.6 的极限论证另有一致估计条件。在原来的状态坐标下，最优决策一般还依赖历史。[Hu、Ji 与 Xue，定理 3.1、4.6](https://doi.org/10.1287/moor.2022.1319)

**领导者要预见跟随者的反应。** 在 Yong 的开环 Stackelberg 博弈中，固定领导者的控制，跟随者先解一个随机 LQ 问题。把最优反应代回去时，跟随者的倒向伴随过程也进入领导者的动态。这样，即便最初的物理状态只有一个前向方程，领导者实际面对的也是 FBSLQ。Yong 推导出随机 Riccati 系统，在相应可解条件下把开环最优控制写成反馈形式。Ding 等进一步研究带马尔可夫切换的无限时域折现博弈，在其折现稳定性与一致凸性假设下证明领导者有唯一最优控制，进而得到唯一开环 Stackelberg 均衡。若式 (5.20) 有稳定化解，定理 5.7 进一步给出领导者开环最优控制的反馈表示。算出一个代数根后，还须检查它诱导的闭环是否满足折现稳定条件。[Yong（2002）](https://doi.org/10.1137/S0363012901391925) · [Ding 等（2025），定理 5.4、5.7](https://doi.org/10.1007/s00245-025-10305-y)

### 每个起点都有唯一最优控制，中途为什么还会改主意？

Wang、Yong 与 Zhou 给出一个连噪声都可以去掉的例子。取 <span markdown="0">\(Y'_s=u_s\)</span>、<span markdown="0">\(Y_T=0\)</span>，在起点 <span markdown="0">\(t\)</span> 以 <span markdown="0">\(\int_t^T(Y_s+u_s+u_s^2)\,ds\)</span> 为成本。由于 <span markdown="0">\(Y_s=-\int_s^T u_r\,dr\)</span>，交换积分次序并配方可得

<div class="study-equation">
\[
J_t(u)=\int_t^T\!\bigl[u_s^2+(1-s+t)u_s\bigr]\,ds,
\qquad u_t^*(s)=\frac{s-t-1}{2}.
\]
</div>

在 <span markdown="0">\(\tau&gt;t\)</span> 重算，最优控制变为 <span markdown="0">\(u_\tau^*(s)=(s-\tau-1)/2\)</span>，两份计划在剩余区间上相差 <span markdown="0">\((\tau-t)/2\)</span>。原因在积分里看得很清楚：今天改变 <span markdown="0">\(u_s\)</span> 会改变此前各时刻的倒向变量；计划起点移到 <span markdown="0">\(\tau\)</span> 后，<span markdown="0">\([t,\tau)\)</span> 上的这部分成本已不在新目标里。初始时刻最优且此后照办的方案称为**预承诺**。若每一时刻都可以重新决策，则可把不同时刻的决策者看成博弈各方，寻找任一时刻的短时偏离都无法带来一阶成本改进的**时间一致均衡**。[Wang、Yong 与 Zhou（2024），例 1.1](https://arxiv.org/pdf/2209.08994#page=5)

这一区别决定了怎样理解近期的 Riccati 结果。Lü 与 Ma（2024）对一类前向方程不含 <span markdown="0">\(Y,Z\)</span> 的模型给出闭环均衡策略的刻画，并在额外条件下证明一维情形的可解性。Lü、Ma 与 Wang（2026）进一步处理矩阵维数一般的情形。在其系数假设、<span markdown="0">\(R\)</span> 与 <span markdown="0">\(G_2\)</span> 一致正定、其余权重半正定，以及权重对起始时刻满足指定单调性等条件下，定理 1.13 证明非对称、非局部的**均衡 Riccati 系统**在整个有限区间唯一可解。相应的线性闭环均衡策略在任一时刻都无从通过短时偏离取得一阶收益。该文 Remark 1.14 把相应的预承诺 Riccati 可解性单列为另一问题。[Lü 与 Ma（2024），定理 1.6、1.12](https://doi.org/10.1051/cocv/2024064) · [Lü、Ma 与 Wang（2026），定理 1.13、Remark 1.14](https://doi.org/10.1137/25M1753140)

信息结构也会改变应用。在一篇研究资产管理的公开预印本中，Lü、Ma 与 Wang 让跟随者能对领导者的闭环决策作最优反应。领导者现在要同时追踪前向状态和受控的倒向 Riccati 方程，即使原始成本是二次的，约化后的问题也出现非线性。这个例子说明，问“反馈是否存在”之前，还须说清反馈是用于实施已选定的开环计划，还是博弈双方在观察新状态后实际采用的决策规则。[Lü、Ma 与 Wang（2026），闭环博弈预印本及资产管理算例](https://arxiv.org/abs/2604.22317)

回到开头的例子，<span markdown="0">\(T=2\)</span> 时从零时刻出发的轨道可以逐条算出，但它们在时刻一相交，单看当时的 <span markdown="0">\(X\)</span> 已经无法分辨以后的轨道。碰到一个新的 FBSLQ 模型，同样值得先问三个具体问题：给定控制能否唯一确定状态？控制者实施原计划还需要记住哪些变量？如果今天重启，优化的又是哪一笔成本？三者的答案，分别决定了应该查哪一个可解性定理、解哪一个 Riccati 方程，以及怎样解释算出的策略。
