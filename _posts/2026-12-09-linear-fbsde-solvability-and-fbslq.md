---
title: "线性耦合 FBSDE 的可解性与正倒向随机 LQ 控制"
date: 2026-12-09 00:00:00 -0700
lang: zh-CN
permalink: /blog/linear-fbsde-solvability-and-fbslq/
categories: [blog]
excerpt: "比较三角结构、短时耦合、单调性和矩阵解耦条件，讨论临界期限和扩散退化的反例，以及预承诺控制与时间一致均衡的区别。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

正倒向随机微分方程（FBSDE）同时给定前向变量 <span markdown="0">\(X\)</span> 的初值和倒向变量 <span markdown="0">\(Y\)</span> 的终端条件。如果前向方程也含有 <span markdown="0">\(Y\)</span> 或它的鞅被积过程 <span markdown="0">\(Z\)</span>，两个方程就要联立求解。即使系数为常数，解的存在性仍可能取决于期限和边界数据。以下在布朗运动的自然增广滤过下讨论平方可积适应解。

## 临界期限与边界条件的相容性

考虑一维线性系统

<div class="study-equation">
\[
dX_s=Y_s\,ds,\qquad dY_s=Z_s\,dW_s,\qquad X_0=x,\quad Y_T=X_T.
\]
</div>

由于 <span markdown="0">\(Y\)</span> 是平方可积鞅，对任意 <span markdown="0">\(r\ge s\)</span> 有 <span markdown="0">\(\mathbb E_sY_r=Y_s\)</span>。将 <span markdown="0">\(X_T=X_s+\int_s^T Y_r\,dr\)</span> 代入终端条件，再取关于 <span markdown="0">\(\mathcal F_s\)</span> 的条件期望，得

<div class="study-equation">
\[
Y_s=\mathbb E_sX_T=X_s+(T-s)Y_s,\qquad (1-T+s)Y_s=X_s.
\]
</div>

当 <span markdown="0">\(T=1\)</span> 时，取 <span markdown="0">\(s=0\)</span> 得 <span markdown="0">\(0\cdot Y_0=x\)</span>。若 <span markdown="0">\(x\ne0\)</span>，系统无解。若 <span markdown="0">\(x=0\)</span>，则任意常数 <span markdown="0">\(c\)</span> 都给出一个解 <span markdown="0">\((X_s,Y_s,Z_s)=(cs,c,0)\)</span>，因此解有无穷多个。[Hu、Ren 与 Touzi 引述的 Fromm–Imkeller 例子](https://doi.org/10.3934/naco.2022010)

当 <span markdown="0">\(T\ne1\)</span> 时，对同一恒等式取微分，比较鞅项得 <span markdown="0">\((1-T+s)Z_s=0\)</span>。由于系数至多在一个时刻为零，<span markdown="0">\(Z=0\)</span> 几乎处处，唯一解为 <span markdown="0">\(Y_s=x/(1-T)\)</span>、<span markdown="0">\(X_s=x+sY_s\)</span>。取 <span markdown="0">\(T=2\)</span>，则每条轨道在 <span markdown="0">\(s=1\)</span> 都有 <span markdown="0">\(X_1=0\)</span>，而 <span markdown="0">\(Y_1=-x\)</span> 随初值而变。因此，从时刻零出发，对每个 <span markdown="0">\(x\)</span> 都有唯一解，但在时刻一无法由当前的 <span markdown="0">\(X_1\)</span> 唯一确定 <span markdown="0">\(Y_1\)</span>。解耦函数关于状态的斜率 <span markdown="0">\(1/(1-T+s)\)</span> 在此处发散。

Antonelli（1993）的线性振子给出另一种边界不相容的情形。在 <span markdown="0">\(dX=Y\,dt,\ dY=-X\,dt+Z\,dW\)</span> 中取 <span markdown="0">\(X_0=x\)</span>、<span markdown="0">\(Y_T=0\)</span>。取期望后，<span markdown="0">\((\mathbb E X,\mathbb E Y)\)</span> 满足线性振子方程，终端条件等价于 约束 <span markdown="0">\(Y_0\cos T=x\sin T\)</span>。因此，当 <span markdown="0">\(T=\pi/2\)</span> 且 <span markdown="0">\(x\ne0\)</span> 时，原系统无解。[Antonelli，第 3 节例 2 的振子模型](https://doi.org/10.1214/aoap/1177005363)

## 线性 FBSDE 的可解条件

设 <span markdown="0">\(W\)</span> 为一维布朗运动，<span markdown="0">\(X\)</span> 和 <span markdown="0">\(Y\)</span> 分别取值于 <span markdown="0">\(\mathbb R^n\)</span> 和 <span markdown="0">\(\mathbb R^m\)</span>，<span markdown="0">\(Z\)</span> 与 <span markdown="0">\(Y\)</span> 同维。考虑以下系统，系数的时间下标从略。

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

以下假设系数有界，随机系数满足通常的适应性和可测性条件，加性输入及边界数据平方可积。解的平方可积性指 <span markdown="0">\(\mathbb E[\sup_{t\le s\le T}(|X_s|^2+|Y_s|^2)+\int_t^T|Z_s|^2ds]&lt;\infty\)</span>。适定性还要求解唯一，并能用数据的变化估计解的变化。

### 可解条件与文献对照

下表中，<span markdown="0">\(L_{\sigma,z}\)</span> 和 <span markdown="0">\(L_g\)</span> 分别为前向扩散关于 <span markdown="0">\(z\)</span>、终端函数关于 <span markdown="0">\(x\)</span> 的 Lipschitz 常数。记 <span markdown="0">\(\operatorname{sym}(A)=(A+A^\top)/2\)</span>。单调性一行的 <span markdown="0">\(M\)</span> 是映射 <span markdown="0">\((x,y,z)\mapsto(-f,b,\sigma)\)</span> 的系数矩阵，其中 <span markdown="0">\(b,\sigma,f\)</span> 分别表示前向漂移、前向扩散和倒向生成元。

<div class="comparison" role="region" tabindex="0" aria-label="线性耦合 FBSDE 可解条件与文献对照" markdown="0" style="max-width:100%; overflow-x:auto;">
<table aria-label="线性耦合 FBSDE 可解条件与文献对照" style="width:100%; min-width:39rem; border-collapse:collapse;">
<thead>
<tr>
<th scope="col">模型</th>
<th scope="col">主要条件</th>
<th scope="col">时域与结论</th>
<th scope="col">文献</th>
</tr>
</thead>
<tbody>
<tr>
<td>三角结构</td>
<td><span markdown="0">\(B_1=C_1=B_2=C_2=0\)</span>，前向漂移和扩散均不含 <span markdown="0">\(Y,Z\)</span></td>
<td>任意有限期限上有唯一解，可依次求解 SDE 和 BSDE</td>
<td><a href="https://arxiv.org/pdf/2201.05016">Hu、Ren、Touzi，§4.2.2</a></td>
</tr>
<tr>
<td>标量 Lipschitz 系统</td>
<td><span markdown="0">\(L_{\sigma,z}L_g&lt;1\)</span></td>
<td>在充分短的区间上有唯一适应解</td>
<td><a href="https://arxiv.org/pdf/1110.4658">Ma 等（2015），定理 6.1</a></td>
</tr>
<tr>
<td>标量、常系数的齐次线性系统</td>
<td><span markdown="0">\(HC_2\ne1\)</span>，允许 <span markdown="0">\(\lvert HC_2\rvert&gt;1\)</span></td>
<td>在充分短的区间上有唯一适应解</td>
<td><a href="https://arxiv.org/pdf/1110.4658#page=33">Ma 等（2015），定理 7.1</a></td>
</tr>
<tr>
<td>满足单调性的耦合系统</td>
<td>同维情形的一组充分条件为 <span markdown="0">\(\operatorname{sym}(M)\preceq-\varepsilon I\)</span>、<span markdown="0">\(\operatorname{sym}(H)\succeq0\)</span>，其中 <span markdown="0">\(\varepsilon&gt;0\)</span></td>
<td>任意给定的有限期限上有唯一适应解</td>
<td><a href="https://doi.org/10.1137/S0363012996313549">Peng 与 Wu（1999），定理 2.6 的特例</a></td>
</tr>
<tr>
<td>确定连续系数的矩阵解耦</td>
<td>下文的终值方程有解 <span markdown="0">\(P\)</span> 覆盖 <span markdown="0">\([t,T]\)</span>，且 <span markdown="0">\((I-PC_2)^{-1}\)</span> 在该区间有界</td>
<td>在该区间唯一可解。齐次解满足 <span markdown="0">\(Y=PX\)</span></td>
<td><a href="https://doi.org/10.1007/s002459900100">Yong（1999），矩形 Riccati 解耦方法</a></td>
</tr>
</tbody>
</table>
</div>

### 短时可解与扩散耦合

三角系统中，先解前向方程即可确定终端随机变量 <span markdown="0">\(HX_T+\eta\)</span>，代入线性 BSDE 便可求出 <span markdown="0">\((Y,Z)\)</span>。对完全耦合系统，一种常用方法是固定倒向过程求解前向方程，再用所得的前向过程更新倒向方程，并证明这个迭代是压缩映射。

漂移经过时间积分，缩短区间可以减小它在估计中的贡献。扩散项中的 <span markdown="0">\(Z\)</span> 则通过终端条件直接影响倒向方程的鞅项。对上面的标量线性模型，一般 Lipschitz 定理可取 <span markdown="0">\(L_{\sigma,z}=\|C_2\|_\infty\)</span>、<span markdown="0">\(L_g=\|H\|_\infty\)</span>。常系数线性模型还保留了 <span markdown="0">\(H\)</span> 与 <span markdown="0">\(C_2\)</span> 的符号，因此可以直接检验 <span markdown="0">\(1-HC_2\)</span> 是否为零。后面的扩散反例给出这个因子的具体来源。

### 单调性与延拓法

在 <span markdown="0">\(\dim X=\dim Y\)</span> 的情形，表中单调性条件所用的矩阵为

<div class="study-equation">
\[
M=\begin{pmatrix}
-A_3&amp;-B_3&amp;-C_3\\
 A_1&amp; B_1&amp; C_1\\
 A_2&amp; B_2&amp; C_2
\end{pmatrix}.
\]
</div>

单调性的作用可以从唯一性证明看出。对两组同数据解之差应用 Itô 公式，<span markdown="0">\(\mathbb E\langle\Delta X_T,\Delta Y_T\rangle\)</span> 等于 <span markdown="0">\(\langle\Delta X,\Delta Y\rangle\)</span> 漂移项的期望积分。由 <span markdown="0">\(\operatorname{sym}(H)\succeq0\)</span>，左端非负。由 <span markdown="0">\(\operatorname{sym}(M)\preceq-\varepsilon I\)</span>，右端至多为 <span markdown="0">\(-\varepsilon\mathbb E\int_t^T(|\Delta X|^2+|\Delta Y|^2+|\Delta Z|^2)\,ds\)</span>，故两解相同。存在性由延拓法得到。Peng 与 Wu 的原定理允许较弱的分项条件，还可以用满秩矩阵配对不同维数的 <span markdown="0">\(X\)</span> 和 <span markdown="0">\(Y\)</span>。

### 确定系数下的矩阵解耦

设系数确定且连续，先令加性输入为零。取 <span markdown="0">\(Y_s=P(s)X_s\)</span> 并比较扩散项。若 <span markdown="0">\(I-PC_2\)</span> 可逆，则 <span markdown="0">\(Z_s=D(s)X_s\)</span>。比较漂移项后得到终值问题

<div class="study-equation">
\[
\begin{aligned}
D&amp;=(I-PC_2)^{-1}P(A_2+B_2P),\\
-\dot P&amp;=A_3+B_3P+C_3D+P(A_1+B_1P+C_1D),\qquad P(T)=H .
\end{aligned}
\]
</div>

若 <span markdown="0">\(P\)</span> 的解覆盖 <span markdown="0">\([t,T]\)</span> 且 <span markdown="0">\((I-PC_2)^{-1}\)</span> 一致有界，把 <span markdown="0">\(Y=PX\)</span> 和 <span markdown="0">\(Z=DX\)</span> 代入前向方程，即得关于 <span markdown="0">\(X\)</span> 的线性 SDE。对任何候选解，残差 <span markdown="0">\(Y-PX\)</span> 满足零终值的线性 BSDE，其唯一解为零。有加性输入时，先解带非齐次项的残差方程即可。这里的 <span markdown="0">\(P\)</span> 是一个 <span markdown="0">\(m\times n\)</span> 矩阵，由状态系数和终端条件决定。

例如 <span markdown="0">\(dX=-Y\,ds+dW,\ -dY=X\,ds-Z\,dW,\ Y_T=0\)</span>。代入 <span markdown="0">\(Y=PX\)</span> 得 <span markdown="0">\(\dot P=P^2-1\)</span> 和 <span markdown="0">\(P(T)=0\)</span>，故 <span markdown="0">\(P(s)=\tanh(T-s)\)</span>、<span markdown="0">\(Z_s=P(s)\)</span>。任意有限期限上均有 <span markdown="0">\(0\le P(s)&lt;1\)</span>。此例的 <span markdown="0">\(M\)</span> 在 <span markdown="0">\(z\)</span> 方向为零，不满足表中的严格负定条件，仍可通过矩阵解耦得到唯一解。

### 随机系数与解耦场

在光滑的确定性 Markov 模型中，Ma、Protter 与 Yong 的四步法通过拟线性 PDE 构造解耦函数，经典结果要求前向扩散非退化。在线性情形，Yong 还从可达性出发，给出一类系统可解的充要条件。如果系数随机，解耦矩阵本身可能含有鞅项，此时相应的方程是矩阵值倒向随机 Riccati 方程。Yong（2006）研究了其中若干可解情形。[Ma、Protter 与 Yong（1994）](https://doi.org/10.1007/BF01192258) · [Yong（1999）](https://doi.org/10.1007/s002459900100) · [Yong（2006）](https://doi.org/10.1007/s00440-005-0452-5)

Ma 等用特征 BSDE 估计解耦场关于状态的斜率。如果相应的上下界 ODE 能在整个区间控制该斜率，并避开扩散消元的奇点，就可以拼接局部解。在若干标量常系数情形，作者给出了这些 ODE 全局有界的判别条件。Hu、Ren 与 Touzi 将解耦场方法推广到路径依赖的多维系统。Liu、Wu 与 Zhang 则对一类线性系统作可逆变换，在新坐标下降低耦合程度，再由等价系统的解恢复原系统的解。[Ma 等（2015），§§5–7](https://doi.org/10.1214/14-AAP1046) · [Hu、Ren 与 Touzi](https://doi.org/10.3934/naco.2022010) · [Liu、Wu 与 Zhang（2022）](https://doi.org/10.1051/cocv/2022073)

## 扩散耦合退化的反例

在 Ma 等（2015）式 (1.2) 的标量模型中，给终端条件加入平方可积的随机扰动 <span markdown="0">\(\eta\)</span>。设 <span markdown="0">\(a\)</span> 为常数，考虑

<div class="study-equation">
\[
dX_s=a Z_s\,dW_s,\qquad dY_s=Z_s\,dW_s,\qquad X_0=x,\quad Y_T=X_T+\eta .
\]
</div>

将 <span markdown="0">\(\eta\)</span> 写成布朗鞅表示 <span markdown="0">\(\eta=\mathbb E\eta+\int_0^T k_s\,dW_s\)</span>，比较终端等式两侧的均值与鞅被积过程，得

<div class="study-equation">
\[
Y_0=x+\mathbb E\eta,\qquad (1-a)Z_s=k_s .
\]
</div>

- 当 <span markdown="0">\(a\ne1\)</span> 时，对任意平方可积的 <span markdown="0">\(\eta\)</span>，均由 <span markdown="0">\(Z_s=k_s/(1-a)\)</span> 得到唯一解。例如 <span markdown="0">\(a=2\)</span> 时，<span markdown="0">\(L_{\sigma,z}L_g=2\)</span>，系统在任意有限期限上仍然适定。
- 当 <span markdown="0">\(a=1\)</span> 且 <span markdown="0">\(\eta=0\)</span> 时，任何平方可积的 <span markdown="0">\(Z\)</span> 都给出一个解，<span markdown="0">\(Y=X=x+\int_0^\cdot Z_s\,dW_s\)</span>。
- 当 <span markdown="0">\(a=1\)</span> 且 <span markdown="0">\(\eta=W_T\)</span> 时，<span markdown="0">\(k_s=1\)</span>，等式 <span markdown="0">\((1-a)Z_s=k_s\)</span> 不相容，故对任意 <span markdown="0">\(T&gt;0\)</span> 都无解。若 <span markdown="0">\(a\ne1\)</span>，同一扰动给出 <span markdown="0">\(\|Z\|_{L^2}=\sqrt{T}/|1-a|\)</span>，因此解估计在 <span markdown="0">\(a\to1\)</span> 时失去一致性。

在临界期限的例子中，边界相容性由 <span markdown="0">\(1-T\)</span> 决定。这里的因子 <span markdown="0">\(1-a\)</span> 来自扩散项，与期限无关。对一般矩阵系统，它对应于扩散消元矩阵 <span markdown="0">\(I-PC_2\)</span>。[Ma 等（2015），式 (1.2)](https://arxiv.org/pdf/1110.4658)

## FBSLQ 的最优控制与反馈表示

在上述线性 FBSDE 中引入控制 <span markdown="0">\(u\)</span>，允许它线性进入漂移、扩散或倒向生成元。正倒向随机线性二次控制问题（FBSLQ）要求在这一状态约束下最小化二次成本。例如，记 <span markdown="0">\(|v|_Q^2=v^\top Qv\)</span>，不含交叉项的成本可以写为

<div class="study-equation">
\[
J_t(u)=\frac12\,\mathbb E_t\!\left[
 |X_T|_{G_1}^2+|Y_t|_{G_2}^2+
 \int_t^T\bigl(|X_s|_Q^2+|Y_s|_M^2+|Z_s|_N^2+|u_s|_R^2\bigr)\,ds\right].
\]
</div>

固定起点 <span markdown="0">\(t\)</span>，考虑无条件成本 <span markdown="0">\(\mathbb E[J_t(u)]\)</span>。若控制到状态是有界仿射映射，各权重有界，状态权重半正定，且 <span markdown="0">\(R\succeq\delta I\)</span>（<span markdown="0">\(\delta&gt;0\)</span>），则成本是平方可积控制空间上的连续、一致凸二次泛函，因此存在唯一最优控制。要给出它的反馈表示，还须解最优性系统。倒向状态对应一个正向伴随，前向状态对应一个倒向伴随。增广系统的 Riccati 方程含有成本权重，这些权重并不出现在前文的状态解耦方程中。[Hu、Ji 与 Xue（2023），§§2–4](https://doi.org/10.1287/moor.2022.1319)

普通前向 LQ 的受控状态是 SDE，FBSDE 出现在最优性系统中。倒向 LQ 给定随机终值，受控状态是 BSDE。完全耦合 FBSLQ 即使给定控制，仍需联立求解前向和倒向状态。Hu、Ji 与 Xue 的例 5.1 和 5.2 分别说明前向 LQ 和倒向 LQ 如何嵌入其框架。[Lim 与 Zhou（2001）](https://doi.org/10.1137/S0363012900374737) · [Hu、Ji 与 Xue，例 5.1–5.2](https://doi.org/10.1287/moor.2022.1319)

### 汇率超调与领导者—跟随者博弈

在 Hu、Ji 与 Xue 的 Dornbusch 汇率超调例子中，国内价格水平是前向变量，汇率满足倒向方程，货币供给是政策变量。货币政策影响价格的演化，而当期汇率取决于对未来基本面的预期。这使国内价格的演化与汇率预期相互依赖。作者在更一般的理性预期模型中讨论了预承诺最优控制、终端罚近似和不定控制权重。最优控制对增广变量有反馈表示，但在原状态坐标下通常还依赖历史。[Hu、Ji 与 Xue（2023），例 2.1](https://doi.org/10.1287/moor.2022.1319)

在 Yong 的开环 Stackelberg 博弈中，固定领导者的控制后，跟随者先解前向 LQ 问题。把跟随者的最优反应代回领导者的问题，跟随者的倒向伴随过程就进入了领导者的状态方程。Ding 等在带马尔可夫切换的无限时域模型中进一步引入折现。这里，代数 Riccati 方程的一个根能否给出最优控制的反馈表示，还取决于它诱导的闭环是否满足折现稳定条件。[Yong（2002）](https://doi.org/10.1137/S0363012901391925) · [Ding 等（2025）](https://doi.org/10.1007/s00245-025-10305-y)

### 预承诺最优控制的时间不一致性

Wang、Yong 与 Zhou 的例 1.1 是一个确定性控制问题。设 <span markdown="0">\(Y'_s=u_s\)</span>、<span markdown="0">\(Y_T=0\)</span>，从时刻 <span markdown="0">\(t\)</span> 起最小化 <span markdown="0">\(\int_t^T(Y_s+u_s+u_s^2)\,ds\)</span>。代入 <span markdown="0">\(Y_s=-\int_s^T u_r\,dr\)</span>，交换积分次序并配方，得

<div class="study-equation">
\[
J_t(u)=\int_t^T\!\bigl[u_s^2+(1-s+t)u_s\bigr]\,ds,
\qquad u_t^*(s)=\frac{s-t-1}{2}.
\]
</div>

若在 <span markdown="0">\(\tau&gt;t\)</span> 重新优化，则 <span markdown="0">\(u_\tau^*(s)=(s-\tau-1)/2\)</span>。在剩余区间上，原计划与新计划之差为 <span markdown="0">\((\tau-t)/2\)</span>。原目标计入了 <span markdown="0">\([t,\tau)\)</span> 上的 <span markdown="0">\(Y\)</span>，而对 <span markdown="0">\(r&lt;\tau\)</span>，<span markdown="0">\(Y_r\)</span> 也依赖 <span markdown="0">\(\tau\)</span> 以后的控制。重新优化时，这部分成本已从目标中消失。预承诺控制按原起点的目标选定整个区间的计划。若允许各时刻重新决策，则可考察时间一致均衡，要求任一时刻的短时偏离均不能带来一阶成本改进。[Wang、Yong 与 Zhou（2024），例 1.1](https://arxiv.org/pdf/2209.08994#page=5)

### FBSLQ 文献中的最优控制与均衡

<div class="comparison" role="region" tabindex="0" aria-label="FBSLQ 的研究问题、结论与文献对照" markdown="0" style="max-width:100%; overflow-x:auto;">
<table aria-label="FBSLQ 的研究问题、结论与文献对照" style="width:100%; min-width:39rem; border-collapse:collapse;">
<thead>
<tr>
<th scope="col">所研究的问题</th>
<th scope="col">主要假设或附加条件</th>
<th scope="col">文献给出的结论</th>
<th scope="col">文献</th>
</tr>
</thead>
<tbody>
<tr>
<td>理性预期下的完全耦合 FBSLQ</td>
<td>在文中的单调性等假设下，增广方程 (3.3) 有解、初端矩阵可逆、扩散消元矩阵的逆有界</td>
<td>定理 3.1 给出预承诺最优控制的反馈表示。定理 4.6 的终端罚近似另需一致估计</td>
<td><a href="https://doi.org/10.1287/moor.2022.1319">Hu、Ji、Xue（2023），定理 3.1、4.6</a></td>
</tr>
<tr>
<td>无限时域、带切换的开环 Stackelberg 博弈</td>
<td>折现稳定性与一致凸性假设 (H1)–(H2)。构造反馈时另假设方程 (5.20) 有稳定化解</td>
<td>定理 5.4 给出唯一开环均衡。定理 5.7 给出其中领导者控制的反馈表示</td>
<td><a href="https://doi.org/10.1007/s00245-025-10305-y">Ding 等（2025），定理 5.4、5.7</a></td>
</tr>
<tr>
<td>有限时域 FBSLQ 的线性闭环均衡</td>
<td>前向方程不含 <span markdown="0">\(Y,Z\)</span>。一维定理要求对角权重 <span markdown="0">\(R(t,t),N(t,t)\)</span> 和控制扩散系数的平方均有正下界，且 <span markdown="0">\(Q,M,G_1\)</span> 非负</td>
<td>定理 1.6 用广义均衡 Riccati 方程刻画策略的存在性。定理 1.12 在上述一维条件及文中的正则性假设下得到唯一均衡策略</td>
<td><a href="https://doi.org/10.1051/cocv/2024064">Lü 与 Ma（2024），定理 1.6、1.12</a></td>
</tr>
<tr>
<td>同类三角模型的多维闭环均衡</td>
<td><span markdown="0">\(R,G_2\)</span> 一致正定，其余权重半正定，权重对起始时刻满足文中的单调性</td>
<td>非对称、非局部的均衡 Riccati 系统在整个有限区间唯一可解</td>
<td><a href="https://doi.org/10.1137/25M1753140">Lü、Ma、Wang（2026），定理 1.13</a></td>
</tr>
</tbody>
</table>
</div>

Lü、Ma 与 Wang 的定理 1.13 处理各时刻短时偏离的一阶最优性。对于同一状态模型，如果控制者在初始时刻一次选定最优计划，所得预承诺 Riccati 方程的可解性是另一个问题。作者在 Remark 1.14 中专门作了区分。[Lü、Ma 与 Wang（2026），Remark 1.14](https://doi.org/10.1137/25M1753140)

闭环信息下的 Stackelberg 博弈还要规定跟随者如何响应领导者的策略。在 Lü、Ma 与 Wang 的资产管理预印本中，跟随者可以针对领导者给出的闭环策略作最优反应。领导者的状态于是包含前向过程和受控的倒向 Riccati 方程，约化后的控制问题出现非线性。这里的反馈规则会改变对方的反应，而开环均衡的反馈表示只描述原均衡控制如何随状态实现。[Lü、Ma 与 Wang（2026），资产管理算例](https://arxiv.org/abs/2604.22317)
