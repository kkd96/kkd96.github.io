---
title: "用随机最大值原理做连续时间强化学习，和动态规划有什么不同？"
date: 2026-12-08 00:00:00 +0000
lang: zh-CN
permalink: /blog/stochastic-maximum-principle-rl/
categories: [blog]
excerpt: "同一个确定性策略梯度，可以先学优势率再求导，也可以用整条轨迹的总成本直接学动作的边际影响。对读 Bo、Huang 与 Wang 的两篇论文，看这两种做法各需什么数据，以及为什么在最优停止中，一个停止差就能比较两条策略。"
author_profile: true
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

假设你能反复运行同一个控制器，记录每一刻的状态和动作，但每次实验结束时只收到一笔总成本。你想知道，下午两点起的十分钟里，把控制量调高一点，总成本会增加还是减少？

先想清楚十分钟以后怎么办。可以继续执行原来记录的动作序列，也可以让原来的反馈规则读取变化后的状态，重新决定接下来的动作。即使扰动的时段和幅度完全相同，**这两次实验测到的边际成本也可能不同**。

这正是用随机最大值原理（SMP）和动态规划原理（DPP）推导策略梯度时，最容易混淆的地方。DPP 从当前策略的延续价值出发，把未来反馈的反应算进今天的动作价值。SMP 先计算已施加的动作发生微小变化时，总成本怎样变化，再沿着反馈规则追踪所有后续动作的变化。对同一个确定性策略，两条路线最后给出**相同的期望策略梯度**。

Lijun Bo、Yijie Huang 和 Jingfei Wang 的两篇论文把这个区别转化成了学习算法。连续控制篇直接用扰动前后的总成本学习 Hamiltonian 的动作梯度，省去了对拟合出的优势率再求导的步骤，代价是要做额外实验。最优停止篇有更强的结构。调整停止强度只改变一条轨迹继续存活的概率，因而可以在同一批完整路径上，用一个标量**停止差**比较两种策略的全部收益。下文沿用第一篇最小化成本、第二篇最大化收益的约定。[连续控制篇，v2](https://arxiv.org/abs/2609.38745v2) · [最优停止篇，v2](https://arxiv.org/abs/2611.36085v2)

[评价 PDE 与最优 HJB](#dpp) · [随机策略梯度](#score-gradient) · [SMP 梯度](#smp) · [十分钟扰动实验](#two-experiments) · [怎样从总成本学习](#learning-control) · [直接学梯度的优势](#gradient-error) · [从停时到强度](#intensity) · [停止差与优势率](#gap-as-slope) · [还原布朗停时](#brownian) · [三种梯度对照](#comparison)

## 一、从动态规划出发，一次短暂的偏离值多少？
{: #dpp}

设 <span markdown="0">\(X_t\in\mathbb R^d\)</span>，动作 <span markdown="0">\(a\in\mathbb R^m\)</span>，<span markdown="0">\(W\)</span> 是多维布朗运动。策略 <span markdown="0">\(u^\psi(t,x)\)</span> 由参数 <span markdown="0">\(\psi\in\mathbb R^p\)</span> 决定。用 <span markdown="0">\(\alpha_t=u^\psi(t,X_t)\)</span> 表示真正施加在系统上的动作过程。给定与参数无关的初值，第一篇考虑

<div class="study-equation">
\[
\begin{aligned}
 dX_t &= b(t,X_t,\alpha_t)\,dt+\sigma(t,X_t,\alpha_t)\,dW_t,\\
 C^\alpha &= \int_0^T f(t,X_t,\alpha_t)\,dt+g(X_T),\\
 J(\psi)&=\mathcal J(\alpha)=\mathbb E[C^\alpha],
 \qquad \inf_\psi J(\psi).
\end{aligned}
\]
</div>

这里 <span markdown="0">\(C^\alpha\)</span> 是单次实验的随机成本，<span markdown="0">\(\mathcal J\)</span> 是对整个控制过程的泛函，<span markdown="0">\(J\)</span> 是把它限制到参数化反馈后得到的函数。模型中允许动作同时影响漂移和扩散。符号 <span markdown="0">\(b,\sigma,f,g\)</span> 供推导使用，学习器能看到的是轨迹数据。[连续控制篇，第 5–6 页，式 (1)–(5)](https://arxiv.org/pdf/2609.38745v2#page=5)

**定义 1（当前策略的价值与优势率）。** 从 <span markdown="0">\((t,x)\)</span> 出发，此后一直执行 <span markdown="0">\(u^\psi\)</span> 的期望剩余成本记为 <span markdown="0">\(V^\psi(t,x)\)</span>。固定动作 <span markdown="0">\(a\)</span> 的空间生成元记为 <span markdown="0">\(\mathcal L^a\)</span>。在价值函数光滑时，定义成本约定下的优势率

<div class="study-equation">
\[
\begin{aligned}
 \mathcal L^a v
 &= b(t,x,a)^\top\nabla_x v
 +\tfrac12\operatorname{tr}\!\left(\sigma\sigma^\top(t,x,a)\nabla_x^2v\right),\\
 A^\psi(t,x,a)&= f(t,x,a)+(\partial_t+\mathcal L^a)V^\psi(t,x).
\end{aligned}
\]
</div>

这个量有可操作的含义。先固定做动作 <span markdown="0">\(a\)</span> 一小段时间 <span markdown="0">\(h\)</span>，随后恢复原策略。把这段成本加上终点的延续价值，用 Itô 公式取期望，得到

<div class="study-equation">
\[
\mathbb E_{t,x}\!\left[\int_t^{t+h} f(s,X_s,a)\,ds
       + V^\psi(t+h,X_{t+h})\right]-V^\psi(t,x)
 = h A^\psi(t,x,a)+o(h).
\]
</div>

优势率为负，说明这段偏离能在一阶近似下节省成本。沿用《连续时间强化学习讲义》第 2.3、2.5 节的区分，**评价**时，未来的动作由当前反馈 <span markdown="0">\(u^\psi\)</span> 指定。**优化**时，在每个时刻和状态都可以重新选择动作。若相应的价值函数足够光滑，动态规划原理分别给出

<div class="study-equation">
\[
\begin{aligned}
 0&=\partial_t V^\psi+\mathcal L^{u^\psi}V^\psi+f(t,x,u^\psi(t,x)),\\
 0&=\partial_t V^*+\inf_a\{\mathcal L^aV^*+f(t,x,a)\},
 \qquad V^\psi(T,x)=V^*(T,x)=g(x).
\end{aligned}
\]
</div>

第一行就是 <span markdown="0">\(A^\psi(t,x,u^\psi(t,x))=0\)</span>。固定反馈后，漂移、协方差和成本都成为给定的时空函数，所以这个后向评价 PDE 对未知量 <span markdown="0">\(V^\psi\)</span> 是线性的。第二行是最优价值的 Hamilton–Jacobi–Bellman（HJB）方程，逐点取下确界使它一般成为非线性方程。<span markdown="0">\(V^*\)</span> 对应全部可容许控制，而第一篇的算法在给定的反馈参数族内更新 <span markdown="0">\(\psi\)</span>。两种价值可以有差距。

### 从优势率到确定性策略梯度

让另一参数 <span markdown="0">\(\psi'\)</span> 生成状态 <span markdown="0">\(X'\)</span>。沿 <span markdown="0">\(X'\)</span> 对旧价值 <span markdown="0">\(V^\psi\)</span> 用 Itô 公式，从起点积分到终点，代入终值，就有

<div class="study-equation">
\[
 J(\psi')-J(\psi)
 =\mathbb E\int_0^T A^\psi(t,X'_t,u^{\psi'}(t,X'_t))\,dt .
\]
</div>

在同一状态 <span markdown="0">\(X'_t\)</span> 处，减去恒等于零的 <span markdown="0">\(A^\psi(t,X'_t,u^\psi(t,X'_t))\)</span>。两个动作可以在该状态直接作差。令 <span markdown="0">\(\psi'=\psi+s e\)</span>，除以 <span markdown="0">\(s\)</span> 后令 <span markdown="0">\(s\to0\)</span>。在论文用于比较两种表示的光滑条件下，沿参数方向 <span markdown="0">\(e\)</span> 的导数为

<div class="study-equation">
\[
 D J(\psi)[e]
 =\mathbb E\int_0^T
 \big\langle \nabla_a A^\psi(t,X_t,\alpha_t),
                  D_\psi u^\psi(t,X_t)[e]\big\rangle\,dt .
\]
</div>

讲义第 7.1–7.2 节给出了另一种推导，也说明了 PDE 在算法中的角色。令 <span markdown="0">\(U_i=\partial_{\psi_i}V^\psi\)</span>，对上面的**固定反馈评价方程**关于 <span markdown="0">\(\psi_i\)</span> 求导。导数落到价值上，得到同一个线性算子作用于 <span markdown="0">\(U_i\)</span>；落到动作上，漂移、协方差和运行成本的变化合并为 <span markdown="0">\(\nabla_a A^\psi\)</span>。在参数微分可与时空微分交换、终端成本与参数无关时，

<div class="study-equation">
\[
\begin{aligned}
 (\partial_t+\mathcal L^{u^\psi})U_i
   &=-\big\langle\partial_{\psi_i}u^\psi(t,x),
        \nabla_a A^\psi(t,x,u^\psi(t,x))\big\rangle,\\
 U_i(T,x)&=0 .
\end{aligned}
\]
</div>

沿当前策略的状态轨迹使用 Feynman–Kac 公式，正好得到前面的期望积分。Cheng、Guo 与 Zhang 的无模型实现利用轨迹学习优势率，再对动作求导；反馈在当前状态取确定动作，训练数据仍可以来自随机探索。DPP 给出评价恒等式，轨迹提供计算梯度所需的信息。[Cheng、Guo 与 Zhang，确定性策略梯度](https://arxiv.org/abs/2509.23711v2)

### DPP 方程怎样变成可用轨迹检验的鞅条件？

上面的生成元含有未知的漂移与扩散，但它们可以从估计方程里消去。保留旧价值 <span markdown="0">\(V^\psi\)</span>，让一个可容许的行为动作过程 <span markdown="0">\(\beta\)</span> 产生状态 <span markdown="0">\(X^\beta\)</span>，沿这条路径用 Itô 公式。把优势率的定义代回去，漂移恰好抵消。假设随机积分平方可积，下面的过程就是鞅：

<div class="study-equation">
\[
 \begin{aligned}
 M_t={}&V^\psi(t,X_t^\beta)-V^\psi(0,X_0)\\
      &+\int_0^t\big[f(s,X_s^\beta,\beta_s)
                       -A^\psi(s,X_s^\beta,\beta_s)\big]ds .
 \end{aligned}
\]
</div>

因此在一段观测窗口上，给定窗口起点的信息，<span markdown="0">\(M\)</span> 的增量应当均值为零。这提供了学习 <span markdown="0">\(V^\psi\)</span> 和 <span markdown="0">\(A^\psi\)</span> 的矩条件。在原策略上 <span markdown="0">\(A^\psi\)</span> 恒为零，可以评价价值；行为动作偏离原策略时，数据才含有其他动作如何影响优势率的信息。

### 随机策略也有评价 PDE，梯度怎样改变动作概率？
{: #score-gradient}

讲义第 5.1–5.3 节研究另一种决策：在同一 <span markdown="0">\((t,x)\)</span>，策略参数 <span markdown="0">\(\theta\)</span> 指定一个动作密度 <span markdown="0">\(p_\theta(a\mid t,x)\)</span>。以下沿用该章的收益最大化、零折现约定，记运行收益为 <span markdown="0">\(r\)</span>、熵温度为 <span markdown="0">\(\gamma\ge0\)</span>，<span markdown="0">\(V^\theta\)</span> 为这项随机策略的价值。先固定密度，记 <span markdown="0">\(\mathcal L^{\pi_\theta}v=\int p_\theta\,\mathcal L^a v\,da\)</span>。条件随机化平均的是生成元，因此扩散部分平均的是协方差 <span markdown="0">\(\sigma\sigma^\top\)</span>。固定随机策略的评价 PDE 与小 <span markdown="0">\(q\)</span> 定义为

<div class="study-equation">
\[
\begin{aligned}
 0&=(\partial_t+\mathcal L^{\pi_\theta})V^\theta
        +\int p_\theta\,[r-\gamma\log p_\theta]\,da,\qquad V^\theta(T,x)=g(x),\\
 q^\theta(t,x,a)&=r(t,x,a)+(\partial_t+\mathcal L^a)V^\theta(t,x).
\end{aligned}
\]
</div>

这仍是关于 <span markdown="0">\(V^\theta\)</span> 的线性方程。它也可写成 <span markdown="0">\(\int p_\theta(q^\theta-\gamma\log p_\theta)\,da=0\)</span>。其中策略平均为零，各个动作的贡献可以不同。若允许在每个 <span markdown="0">\((t,x)\)</span> 优化整个密度 <span markdown="0">\(p\)</span>，讲义第 3.5 节的**探索 HJB** 则写为

<div class="study-equation">
\[
 0=\partial_t V_\gamma^*+
 \sup_p \int p(a)\big[\mathcal L^a V_\gamma^*+r(t,x,a)-\gamma\log p(a)\big]\,da .
\]
</div>

它与当前策略的评价 PDE 对应不同的未知函数。下面要计算的是当前密度稍作改变时的收益变化，因此回到固定策略的方程求导。

令 <span markdown="0">\(s_\theta=\nabla_\theta\log p_\theta\)</span> 为得分函数。在密度相对固定参考测度为正、支持集与参数无关且可交换微分和积分时，<span markdown="0">\(\nabla_\theta p_\theta=p_\theta s_\theta\)</span>，对归一化条件求导得到 <span markdown="0">\(\int p_\theta s_\theta\,da=0\)</span>。对评价 PDE 求参数导数时，直接微分熵中的对数带来的项因此消失，微分积分权重带来的熵项仍然保留。令 <span markdown="0">\(U=\nabla_\theta V^\theta\)</span>，可得

<div class="study-equation">
\[
\begin{aligned}
 F_\theta(t,x)&=\int p_\theta(a\mid t,x)\,s_\theta(t,x,a)
           \big[q^\theta(t,x,a)-\gamma\log p_\theta(a\mid t,x)\big]\,da,\\
 (\partial_t+\mathcal L^{\pi_\theta})U&=-F_\theta,\qquad U(T,x)=0,\\
 U(t,x)&=\mathbb E^{\pi_\theta}_{t,x}\int_t^T F_\theta(s,X_s)\,ds .
\end{aligned}
\]
</div>

两个梯度公式都来自 Feynman–Kac 表示。若要移动一个确定动作，就要知道优势率在这个动作附近的**斜率**。若要改变抽到某个动作的概率，就用策略的**得分函数**给熵调整后的收益信号加权。前者要有目标动作附近的信息，后者可以用已知密度计算得分，再以小 <span markdown="0">\(q\)</span> 或奖励与价值增量估计收益信号。[Jia 与 Zhou，随机策略梯度的评价方程与轨迹表示](https://jmlr.org/papers/v23/21-1387.html) · [Jia 与 Zhou，小 q 的定义与鞅条件](https://jmlr.org/papers/v24/22-0755.html)

这里的“随机”指策略按分布抽取动作。确定性策略也可以用小批量随机轨迹训练。两类方法都可以用轨迹估计梯度，无须先数值求解最优 HJB。接下来回到第一篇的确定性反馈和成本最小化问题，看看 SMP 怎样从另一种实验中得到同一个梯度。

## 二、从随机最大值原理出发，动作的变化经过哪条路径？
{: #smp}

参数变化会改变反馈规则，也会改变规则下一次读到的状态。记 <span markdown="0">\(S_t=\left.\partial_s X^{\psi+s e}_t\right|_{s=0}\)</span>，其中两条状态轨迹使用同一初值、同一布朗驱动。沿基准轨迹简记 <span markdown="0">\(u_x=D_xu^\psi(t,X_t)\)</span>。实际动作的一阶变化为

<div class="study-equation">
\[
 v_t=\left.\partial_s u^{\psi+s e}(t,X^{\psi+s e}_t)\right|_{s=0}
     =D_\psi u^\psi(t,X_t)[e]+u_x S_t .
\]
</div>

把状态方程与期望成本分别求导。下式中 <span markdown="0">\(b_x,b_a\)</span> 等都沿基准轨迹取值，多维扩散的导数按列作用。原文假设动力学对状态和动作二次可微且一、二阶导数有界，成本有相应的二阶导数界，策略对状态、参数满足规定的光滑与增长控制。这些条件用于保证变分存在、交换求导与期望并控制误差。[连续控制篇，假设 1、引理 3.1](https://arxiv.org/pdf/2609.38745v2#page=6)

<div class="study-equation">
\[
\begin{aligned}
 dS_t &= (b_x S_t+b_a v_t)\,dt+(\sigma_x S_t+\sigma_a v_t)\,dW_t,
 \qquad S_0=0,\\
 DJ(\psi)[e]
 &=\mathbb E\!\left[
 \int_0^T(f_x^\top S_t+f_a^\top v_t)\,dt+g_x(X_T)^\top S_T\right].
\end{aligned}
\]
</div>

**定义 2（开环变分的伴随过程）。** 令 <span markdown="0">\(U:V=\operatorname{tr}(U^\top V)\)</span> 为矩阵内积。引入 Hamiltonian 和伴随倒向随机微分方程（BSDE）

<div class="study-equation">
\[
\begin{aligned}
 H(t,x,a,y,z)&=f(t,x,a)+b(t,x,a)^\top y+\sigma(t,x,a):z,\\
 dY_t&=-H_x(t,X_t,\alpha_t,Y_t,Z_t)\,dt+Z_t\,dW_t,\qquad
 Y_T=\nabla g(X_T).
\end{aligned}
\]
</div>

<span markdown="0">\(H_x\)</span> 取偏导时保持动作 <span markdown="0">\(a\)</span> 不动。这里“开环”指变分所采用的坐标：先把已实施的控制看成一个适应过程，允许沿另一个适应过程扰动它。生成基准轨迹的策略仍是状态反馈。

<section class="notice--info" aria-labelledby="smp-gradient">
<h3 id="smp-gradient">命题 1　沿反馈轨迹的 SMP 策略梯度</h3>
<p>Hamiltonian 的动作偏导与已实施动作的全变分配对，积分取期望后等于期望总成本的方向导数。</p>
</section>

**证明。** 对 <span markdown="0">\(Y_t^\top S_t\)</span> 用 Itô 乘积公式。二次变差贡献 <span markdown="0">\(Z_t:(\sigma_x S_t+\sigma_a v_t)\,dt\)</span>。其中含 <span markdown="0">\(\sigma_x\)</span> 的项和含 <span markdown="0">\(b_x\)</span> 的项都被 <span markdown="0">\(-H_x^\top S_t\)</span> 抵消。取期望后，局部鞅项在上述可积条件下消失，余下

<div class="study-equation">
\[
\begin{aligned}
 \mathbb E[g_x(X_T)^\top S_T]
 &=\mathbb E\int_0^T
   \left[-f_x^\top S_t+(H_a-f_a)^\top v_t\right]dt,\\
 DJ(\psi)[e]
 &=\mathbb E\int_0^T
   \left\langle H_a(t,X_t,\alpha_t,Y_t,Z_t),
   D_\psi u^\psi(t,X_t)[e]+u_x S_t\right\rangle dt .
\end{aligned}
\]
</div>

把两个期望积分并排写出来，区别就集中在一对相互配套的量上。记 <span markdown="0">\(m_t=D_\psi u^\psi(t,X_t)[e]\)</span>，<span markdown="0">\(h_t=H_a(t,X_t,\alpha_t,Y_t,Z_t)\)</span>。连续控制篇的引理 3.5 给出

<div class="study-equation">
\[
\begin{aligned}
 DJ(\psi)[e]
 &=\mathbb E\int_0^T\langle\nabla_a A^\psi(t,X_t,\alpha_t),m_t\rangle\,dt
       &&\text{(DPP)}\\
 &=\mathbb E\int_0^T\langle h_t,m_t+u_x S_t\rangle\,dt
       &&\text{(SMP)} .
\end{aligned}
\]
</div>

第一行保持状态固定，考察反馈函数对参数的偏导。第二行跟踪实际动作的全部变化。如果直接把第一行的 <span markdown="0">\(\nabla_a A^\psi\)</span> 换成 <span markdown="0">\(h_t\)</span>，就漏掉了状态变化带来的反馈响应。[连续控制篇，引理 3.1、3.5，式 (10)、(31)](https://arxiv.org/pdf/2609.38745v2#page=12)

### 为什么伴随变量通常不等于价值的空间梯度？

令 <span markdown="0">\(\bar Y_t=\nabla_x V^\psi(t,X_t)\)</span>，<span markdown="0">\(\bar Z_t=\nabla_x^2V^\psi(t,X_t)\,\sigma(t,X_t,\alpha_t)\)</span>。要对价值的空间梯度再用 Itô 公式，原文假设 <span markdown="0">\(V^\psi\)</span> 和 <span markdown="0">\(\nabla_xV^\psi\)</span> 都具有 <span markdown="0">\(C^{1,2}\)</span> 正则性。对策略评价方程关于 <span markdown="0">\(x\)</span> 作**全导数**时，动作 <span markdown="0">\(u^\psi(t,x)\)</span> 也随 <span markdown="0">\(x\)</span> 变，于是

<div class="study-equation">
\[
\begin{aligned}
 d\bar Y_t
 &=-\big[H_x(t,X_t,\alpha_t,\bar Y_t,\bar Z_t)
     +u_x^\top H_a(t,X_t,\alpha_t,\bar Y_t,\bar Z_t)\big]dt
     +\bar Z_t\,dW_t,\\
 \nabla_a A^\psi(t,X_t,\alpha_t)&=H_a(t,X_t,\alpha_t,\bar Y_t,\bar Z_t).
\end{aligned}
\]
</div>

第二行把扩散的影响也算进了动作偏导。对 <span markdown="0">\(\tfrac12\operatorname{tr}(\sigma\sigma^\top V_{xx})\)</span> 求导，乘积法则产生两项，Hessian 的对称性使两项相等，正好消去系数 <span markdown="0">\(1/2\)</span>。再看第一行，闭环伴随的驱动多出 <span markdown="0">\(u_x^\top H_a\)</span>。这项记录了状态变化如何影响未来的动作。若反馈与状态无关，<span markdown="0">\(u_x=0\)</span>，两条伴随方程在相同终值下重合。一般反馈下，两种表示把这部分影响放在了不同的位置。[连续控制篇，第 12–13 页及附录 B 的式 (65)–(66)](https://arxiv.org/pdf/2609.38745v2#page=12)

### 例 1　同样扰动十分钟，为什么测到两个数？
{: #two-experiments}

取 <span markdown="0">\(dX_t=a_t\,dt+dW_t\)</span>，反馈 <span markdown="0">\(u^\psi(t,x)=x+\psi\)</span>，只在终点收取成本 <span markdown="0">\(g(X_T)=X_T\)</span>。固定初值 <span markdown="0">\(x_0\)</span> 和同一条布朗路径，考察 <span markdown="0">\(\psi\in[-1,1]\)</span> 的内点。把下午两点开始的十分钟记为 <span markdown="0">\(I=[s,s+h]\)</span>。两次实验都在这个窗口额外施加 <span markdown="0">\(\varepsilon\)</span>，记扰动轨迹与原轨迹之差为 <span markdown="0">\(D_t\)</span>。

**实验 A，扰动已记录的动作。** 在原有动作过程 <span markdown="0">\(\alpha_t\)</span> 上加 <span markdown="0">\(\varepsilon\mathbf 1_I(t)\)</span>，窗口结束后照原序列执行。两条状态方程相减，噪声消去，得到 <span markdown="0">\(dD_t=\varepsilon\mathbf 1_I(t)\,dt\)</span>。终端成本增加 <span markdown="0">\(\varepsilon h\)</span>，所以单位时间、单位扰动的边际成本为 <span markdown="0">\(1\)</span>。这正是开环伴随 <span markdown="0">\(Y_t=1,\ Z_t=0\)</span> 给出的 <span markdown="0">\(H_a=1\)</span>。

**实验 B，扰动反馈规则。** 控制器始终读取新状态，只在窗口内额外加 <span markdown="0">\(\varepsilon\)</span>。此时动作差为 <span markdown="0">\(D_t+\varepsilon\mathbf 1_I(t)\)</span>，所以

<div class="study-equation">
\[
 \dot D_t=D_t+\varepsilon\mathbf 1_I(t),\quad D_0=0,\qquad
 D_T=\varepsilon\int_s^{s+h}e^{T-r}\,dr .
\]
</div>

把 <span markdown="0">\(D_T\)</span> 除以 <span markdown="0">\(\varepsilon h\)</span> 并令 <span markdown="0">\(h\downarrow0\)</span>，得到 <span markdown="0">\(e^{T-s}\)</span>。扰动越早，反馈放大初始差异的时间越长。直接求原反馈下的条件期望，可以验证这是优势率的动作偏导

<div class="study-equation">
\[
\begin{aligned}
 V^\psi(t,x)&=e^{T-t}x+\psi(e^{T-t}-1),\\
 A^\psi(t,x,a)&=e^{T-t}(a-x-\psi).
\end{aligned}
\]
</div>

**为什么最后的策略梯度又相同？** 现在把参数 <span markdown="0">\(\psi\)</span> 在整个时段内都提高一点。方向 <span markdown="0">\(e=1\)</span> 对应 <span markdown="0">\(m_t=1\)</span>，状态敏感度满足 <span markdown="0">\(\dot S_t=S_t+1,\ S_0=0\)</span>，因而实际动作的全变分为 <span markdown="0">\(1+S_t=e^t\)</span>。代入两条公式，

<div class="study-equation">
\[
 \underbrace{\int_0^T 1\cdot e^t\,dt}_{\mathrm{SMP}}
 = e^T-1
 =\underbrace{\int_0^T e^{T-t}\cdot 1\,dt}_{\mathrm{DPP}} .
\]
</div>

SMP 在时刻 <span markdown="0">\(t\)</span> 计入从开头积累到现在的动作变化，DPP 在同一时刻计入从现在延续到终点的反馈效应。若用实验 A 测得的 <span markdown="0">\(1\)</span> 直接乘反馈偏导 <span markdown="0">\(1\)</span>，积分只得到 <span markdown="0">\(T\)</span>。取 <span markdown="0">\(T=1\)</span>，真实梯度约为 <span markdown="0">\(1.718\)</span>，漏算反馈会把它估成 <span markdown="0">\(1\)</span>。

## 三、只给出每条轨迹的总成本，怎样学习 Hamiltonian 梯度？
{: #learning-control}

SMP 公式含有未知的 <span markdown="0">\((Y,Z)\)</span> 和模型系数。能够开展学习的原因是，固定 Markov 策略后，原文引理 3.2 给出确定的**解耦场** <span markdown="0">\(w^\psi\)</span>，使 <span markdown="0">\(Y_t=w^\psi(t,X_t)\)</span>，<span markdown="0">\(Z_t=D_xw^\psi(t,X_t)\sigma(t,X_t,\alpha_t)\)</span>。于是沿策略的 <span markdown="0">\(H_a\)</span> 可以写成一个只依赖 <span markdown="0">\((t,x)\)</span> 的向量函数 <span markdown="0">\(h_\psi(t,x)\)</span>。学习器以 <span markdown="0">\(h_\theta\)</span> 逼近这个函数，省去了逐条轨迹重建伴随过程的步骤。[连续控制篇，引理 3.2，式 (13)–(17)](https://arxiv.org/pdf/2609.38745v2#page=8)

**内层，如何给一个看不见的目标做回归？** 以当前策略在时间和状态上的访问分布为权重，定义损失

<div class="study-equation">
\[
 L(\theta;\psi)=\tfrac12\mathbb E\int_0^T
       \|h_\theta(t,X_t)-h_\psi(t,X_t)\|^2dt .
\]
</div>

在基准路径上取某个参数方向 <span markdown="0">\(\beta_{j,t}=\partial_{\theta_j}h_\theta(t,X_t)\)</span>。将命题 1 的开环变分计算直接应用于 <span markdown="0">\(\alpha+\varepsilon\beta_j\)</span>，得到

<div class="study-equation">
\[
\begin{aligned}
 D\mathcal J(\alpha)[\beta_j]
 &=\mathbb E\int_0^T h_\psi(t,X_t)^\top\beta_{j,t}\,dt,\\
 \partial_{\theta_j}L
 &=\mathbb E\int_0^T h_\theta(t,X_t)^\top\beta_{j,t}\,dt
       -D\mathcal J(\alpha)[\beta_j],\\
 D\mathcal J(\alpha)[\beta_j]
 &\simeq\frac{\mathcal J(\alpha+\varepsilon\beta_j)-\mathcal J(\alpha)}
               {\varepsilon}.
\end{aligned}
\]
</div>

第二行右侧的第一项可以从基准轨迹和自己的函数 <span markdown="0">\(h_\theta\)</span> 算出。剩下的方向导数，使用第三行的平均总成本差商估计。这一步对应例 1 的实验 A。基准动作和扰动方向都按原轨迹确定，只改变实际施加的动作过程。

一次实验只能告诉我们沿选定方向的平均变化。若 <span markdown="0">\(h_\theta\)</span> 有 <span markdown="0">\(q\)</span> 个参数，原文算法 1 在一次内层更新中沿 <span markdown="0">\(q\)</span> 个参数方向收集扰动成本。这样即使看不到每个时刻的运行成本 <span markdown="0">\(f\)</span>，也可以训练梯度函数。能辨认哪些变化，取决于扰动方向和样本访问过的状态。

**外层，如何更新策略？** 对策略的第 <span markdown="0">\(i\)</span> 个参数，用同一初值、同一噪声分别跑 <span markdown="0">\(u^\psi\)</span> 与 <span markdown="0">\(u^{\psi+\delta e_i}\)</span>，估计状态敏感度。记 <span markdown="0">\(\widehat{\mathbb E}\)</span> 为样本均值，积分在时间网格上求和。一次更新的第 <span markdown="0">\(i\)</span> 个分量为

<div class="study-equation">
\[
\begin{aligned}
 \widehat S_{i,t}&=\frac{X_t^{\psi+\delta e_i}-X_t^\psi}{\delta},\\
 \widehat G_i&=\widehat{\mathbb E}\int_0^T
 h_\theta(t,X_t^\psi)^\top
 \left(\partial_{\psi_i}u^\psi(t,X_t^\psi)
             +D_xu^\psi(t,X_t^\psi)\widehat S_{i,t}\right)dt,\\
 \psi_i^{\,\mathrm{new}}&=\psi_i-\kappa\,\widehat G_i .
\end{aligned}
\]
</div>

外层对应例 1 的实验 B。对 <span markdown="0">\(p\)</span> 个策略参数分别改变反馈并重新生成轨迹，再用同一初值和同一噪声与基准轨迹配对。引理 3.4 给出均方误差界 <span markdown="0">\(\mathbb E\sup_{t\le T}|\widehat S_{i,t}-S_{i,t}|^2\le C\delta^2\)</span>。这说明了为什么即便未知 <span markdown="0">\(b,\sigma,f,g\)</span>，仍能更新策略，也解释了为什么一批无法重放的历史记录很难直接支持这套差分算法。[连续控制篇，算法 1，第 4–16 行](https://arxiv.org/pdf/2609.38745v2#page=11)

### 直接学梯度，究竟省了哪一步？
{: #gradient-error}

固定 <span markdown="0">\((t,x)\)</span>，设动作是一维的，目标动作为 <span markdown="0">\(a_0=u^\psi(t,x)\)</span>。把真实优势率简写成 <span markdown="0">\(A(a)\)</span>。下面这个小例子展示了先拟合函数、再对动作求导时可能出现的误差。令

<div class="study-equation">
\[
 \widehat A_n(a)=A(a)+\frac{\sin(n(a-a_0))}{n}.
\]
</div>

在目标动作处，<span markdown="0">\(\widehat A_n(a_0)=A(a_0)=0\)</span>，在整个动作区间上，函数值误差至多为 <span markdown="0">\(1/n\)</span>。但求导后，<span markdown="0">\(\widehat A_n'(a_0)-A'(a_0)=1\)</span>。取 <span markdown="0">\(a_0=0\)</span>、<span markdown="0">\(A(a)=-0.4a\)</span>，真实斜率为 <span markdown="0">\(-0.4\)</span>，拟合斜率却始终是 <span markdown="0">\(0.6\)</span>。若按局部斜率降低成本，真实曲线建议把动作调大，拟合曲线却建议调小。

{% include smp-slope.html %}

这个例子说明，从优势率的拟合质量推断策略梯度的精度，还得控制动作导数误差。再看 SMP。假设状态敏感度已精确算出，只将真实的 <span markdown="0">\(h_\psi\)</span> 换成 <span markdown="0">\(h_\theta\)</span>，把得到的方向导数记作 <span markdown="0">\(G_\theta[e]\)</span>。对命题 1 的期望积分应用 Cauchy–Schwarz 不等式，得到

<div class="study-equation">
\[
\begin{aligned}
 |G_\theta[e]-DJ(\psi)[e]|
 &=\left|\mathbb E\int_0^T
 \langle h_\theta(t,X_t)-h_\psi(t,X_t),v_t\rangle\,dt\right|\\
 &\le \sqrt{2L(\theta;\psi)}
       \left(\mathbb E\int_0^T\|v_t\|^2dt\right)^{1/2}.
\end{aligned}
\]
</div>

**内层的拟合误差可以直接用来估计外层的梯度误差。** 再计入状态敏感度差商，原文在其假设下得到这两项误差的合并上界 <span markdown="0">\(C(\delta+\sqrt{L})\)</span>。有限样本和时间离散还会带来额外误差。实际需要的轨迹数取决于参数维数、扰动尺度和成本噪声。[连续控制篇，第 13 页的比较](https://arxiv.org/pdf/2609.38745v2#page=13) · [定理 4.3 的证明，式 (54) 后](https://arxiv.org/pdf/2609.38745v2#page=21)

**收敛结论的范围。** 内层步长 <span markdown="0">\(\eta_k\to0\)</span>、<span markdown="0">\(\sum_k\eta_k=\infty\)</span>、<span markdown="0">\(\sum_k\eta_k\varepsilon_k^2&lt;\infty\)</span> 时，在论文的假设与数值误差控制下，内层损失有极限，损失梯度趋零。设 <span markdown="0">\(L_n\)</span> 是第 <span markdown="0">\(n\)</span> 次外层更新使用的实际残余拟合损失。若外层步长满足

<div class="study-equation">
\[
 \kappa_n\to0,\qquad \sum_n\kappa_n=\infty,\qquad
 \sum_n\kappa_n(\delta_n^2+L_n)&lt;\infty ,
\]
</div>

并按证明控制蒙特卡洛与离散误差，定理 4.3 得到 <span markdown="0">\(J(\psi_n)\)</span> 收敛且 <span markdown="0">\(\|\nabla_\psi J(\psi_n)\|\to0\)</span>。内层驻点本身并不保证 <span markdown="0">\(L_n\)</span> 足够小，外层梯度趋零也允许非全局最优的驻点。读到数值图中“接近真最优”时，需要与这里的理论结论区分。[连续控制篇，第 13–14 页，命题 4.1、定理 4.3](https://arxiv.org/pdf/2609.38745v2#page=13)

### 回到数值实验，怎样知道学到的反馈是对的？

第一篇的线性二次（LQ）算例可以给出独立的解析标尺。模型为 <span markdown="0">\(dX=(\mu X+a)\,dt+\sigma\,dW\)</span>，运行成本为 <span markdown="0">\((A X^2+B a^2)/2\)</span>，终端成本为 <span markdown="0">\(C X_T^2/2\)</span>，其中 <span markdown="0">\(A,B,C>0\)</span>。先固定一个反馈 <span markdown="0">\(a=-K(t)x\)</span>，写 <span markdown="0">\(V^K(t,x)=P_K(t)x^2/2+c_K(t)\)</span>。将它代入固定策略评价 PDE，取 <span markdown="0">\(x^2\)</span> 的系数，得到

<div class="study-equation">
\[
 P_K'+2(\mu-K)P_K+A+BK^2=0,\qquad P_K(T)=C .
\]
</div>

<span markdown="0">\(K\)</span> 已给定，上式对待求的 <span markdown="0">\(P_K\)</span> 是线性的。若现在要求最优反馈，写 <span markdown="0">\(V^*(t,x)=P(t)x^2/2+c(t)\)</span>。HJB 中与动作有关的两项是 <span markdown="0">\(Ba^2/2+Pxa\)</span>。配方后最小点为 <span markdown="0">\(a^*=-Px/B\)</span>。此时反馈增益本身取决于 <span markdown="0">\(P\)</span>，比较 <span markdown="0">\(x^2\)</span> 系数和常数项给出

<div class="study-equation">
\[
\begin{aligned}
 P'+2\mu P-P^2/B+A&=0,& P(T)&=C,\\
 c'+\tfrac12\sigma^2P&=0,& c(T)&=0 .
\end{aligned}
\]
</div>

再从 SMP 检验，<span markdown="0">\(H_a=Ba+Y\)</span>。取 <span markdown="0">\(Y_t=P(t)X_t^*\)</span>，对乘积求微分并用上面的 Riccati 方程，便有

<div class="study-equation">
\[
 dY_t=-(A X_t^*+\mu Y_t)\,dt+P(t)\sigma\,dW_t,\qquad Y_T=CX_T^* .
\]
</div>

这正是伴随方程。因此解析最优策略上 <span markdown="0">\(H_a=0\)</span>。这也解释了论文图 2 分别比较反馈曲线与总成本的用意。这里学到的动作既有函数形式可比，又有表现可验。

原文 LQ 实验取 <span markdown="0">\(T=1\)</span>、<span markdown="0">\(\mu=0.5\)</span>、<span markdown="0">\(\sigma=0.2\)</span>、<span markdown="0">\(A=C=1\)</span> 和 <span markdown="0">\(B=0.2\)</span>，每轮训练用 512 条轨迹，图 2 左图固定 <span markdown="0">\(x=1\)</span> 考察一整段时间。第二个实验研究指数效用下的投资，风险资产投入额同时改变财富漂移和扩散，梯度中由 <span markdown="0">\(\sigma_a\)</span> 产生的项也参与更新。论文用 ReLU 网络拟合策略与梯度场，以解析投资策略作参照。前一个实验利用了解的结构，后一个实验中的网络光滑性超出了定理可直接验证的范围；两者提供的是对特定算例的数值检验。[连续控制篇，第 15–18 页，图 1–3](https://arxiv.org/pdf/2609.38745v2#page=15)

## 四、最优停止怎样变成一个可扰动的控制问题？
{: #intensity}

再看一份美式看跌期权。改变行权规则，影响的是你能在何时拿到多少钱。只要交易者的行权行为不影响标的价格，同一条完整价格路径就可以用来评价许多条行权规则。这一处结构差异，使第二篇能把“动作稍作改变有什么影响”推进到“换掉整条策略能多得多少”。

第二篇改为**最大化收益**。状态扩散 <span markdown="0">\(dX_t=b(t,X_t)\,dt+\sigma(t,X_t)\,dW_t\)</span> 自主演化。记 <span markdown="0">\(f_t=f(t,X_t)\)</span>、<span markdown="0">\(g_t=g(t,X_t)\)</span>，<span markdown="0">\(\mathcal T^W_{[0,T]}\)</span> 表示只使用初始状态和截至当时的布朗信息、且不超过 <span markdown="0">\(T\)</span> 的停时。目标为

<div class="study-equation">
\[
 \Phi_t=\int_0^t f_s\,ds+g_t,\qquad
 J_{\rm stop}(\tau)=\mathbb E[\Phi_\tau],\qquad
 V=\sup_{\tau\in\mathcal T^W_{[0,T]}}J_{\rm stop}(\tau).
\]
</div>

记 <span markdown="0">\(U(t,x)\)</span> 为从 <span markdown="0">\((t,x)\)</span> 重启的最优剩余收益，<span markdown="0">\(\mathcal L\)</span> 为这次不含动作的空间生成元。DPP 在每个点比较“立即领取 <span markdown="0">\(g\)</span>”与“再走一步”。在光滑区域，其障碍问题写成

<div class="study-equation">
\[
 \max\{g-U,\ \partial_t U+\mathcal L U+f\}=0,\qquad U(T,x)=g(T,x).
\]
</div>

继续区域满足 <span markdown="0">\(U>g\)</span> 及 <span markdown="0">\(\partial_t U+\mathcal LU+f=0\)</span>，停止区域满足 <span markdown="0">\(U=g\)</span>。即使自由边界处缺乏经典导数，变分不等式仍可在适当的弱解或黏性解意义下理解。为了让轨迹直接告诉我们怎样调整决策，第二篇改用一个可以连续调节的动作。

**定义 3（累计强度与生存概率）。** 给定非负适应强度 <span markdown="0">\(\lambda_t\)</span>，设 <span markdown="0">\(A_t^\lambda=\int_0^t\lambda_sds\)</span>、<span markdown="0">\(L_t^\lambda=\exp(-A_t^\lambda)\)</span>。另取独立于初始状态和整条布朗路径的 <span markdown="0">\(\xi\sim{\rm Exp}(1)\)</span>，定义

<div class="study-equation">
\[
 \tau_y^\lambda=\inf\{t\ge0:A_t^\lambda\ge y\}\wedge T,\qquad
 \tau_\xi^\lambda=\inf\{t\ge0:A_t^\lambda\ge\xi\}\wedge T .
\]
</div>

给定整条原始路径后，在 <span markdown="0">\(t&lt;T\)</span> 仍然存活的概率为 <span markdown="0">\(L_t^\lambda\)</span>，在 <span markdown="0">\([t,t+dt)\)</span> 停止的条件概率质量为 <span markdown="0">\(L_t^\lambda\lambda_t\,dt\)</span>，到期时剩余的质量为 <span markdown="0">\(L_T^\lambda\)</span>。分别计算运行收益、提前停止收益和到期收益，再对路径取平均，就得到引理 3.1 的两种表示

<div class="study-equation">
\[
\begin{aligned}
 \mathcal J_{\rm st}(\lambda)
 &=\mathbb E\!\left[\int_0^T L_t^\lambda(f_t+\lambda_tg_t)\,dt
                         +L_T^\lambda g_T\right]\\
 &=\int_0^\infty Q^\lambda(y)e^{-y}\,dy,\qquad
 Q^\lambda(y)=J_{\rm stop}(\tau_y^\lambda).
\end{aligned}
\]
</div>

每个固定 <span markdown="0">\(y\)</span> 给出的 <span markdown="0">\(\tau_y^\lambda\)</span> 都属于原来的停时集合，因此其加权平均至多为 <span markdown="0">\(V\)</span>。反向逼近可以这样理解：对给定停时 <span markdown="0">\(\tau\)</span>，在 <span markdown="0">\(\tau\)</span> 前保持很低的强度，之后切换到很高的强度。随着强度两端拉开，提前误停的概率与过了 <span markdown="0">\(\tau\)</span> 才停止的延迟都变小。对全部可容许强度取上确界，可恢复原停止问题的值。用于学习时原文取 <span markdown="0">\(M>1\)</span>，把强度限制到 <span markdown="0">\([M^{-1},M]\)</span>，记截断最优值为 <span markdown="0">\(V^M\)</span>。在论文关于动力学、收益的 Lipschitz、增长及矩条件下，有

<div class="study-equation">
\[
 0\le V-V^M\le C\big(M^{-2}+M^{-1}+M^{-1/2}\big)=:\varepsilon_M ,
 \qquad V^M\uparrow V .
\]
</div>

所以即使把一个固定 <span markdown="0">\(M\)</span> 的控制问题解得很精确，与原停时问题之间仍有可量化的截断误差。[最优停止篇，第 4–7 页，引理 3.1–3.4](https://arxiv.org/pdf/2611.36085v2#page=4)

## 五、为什么只学一个停止差，就能改进整条策略？
{: #improvement}

把状态增广为 <span markdown="0">\((X_t,L_t)\)</span>，其中 <span markdown="0">\(dL_t=-\lambda_tL_t\,dt\)</span>。假设当前生存质量是 <span markdown="0">\(\ell\)</span>，对这份质量的伴随变量是 <span markdown="0">\(p\)</span>。动作 <span markdown="0">\(a\)</span> 产生即时终止收益 <span markdown="0">\(\ell a g\)</span>，又通过 <span markdown="0">\(dL\)</span> 引入 <span markdown="0">\(-\ell a p\)</span>。把与动作无关的 <span markdown="0">\(X\)</span> 部分略写为 <span markdown="0">\(H_X\)</span>，Hamiltonian 就是

<div class="study-equation">
\[
 H=H_X+\ell f+\ell a(g-p).
\]
</div>

对 <span markdown="0">\(\ell\)</span> 求偏导可直接读出**生存分量**的伴随方程。对固定 Markov 强度 <span markdown="0">\(\lambda(t,x)\)</span>，记从 <span markdown="0">\((t,x)\)</span> 以单位生存质量重新开始的剩余收益为 <span markdown="0">\(v^\lambda(t,x)\)</span>。由 <span markdown="0">\(d(L^\lambda P^\lambda)\)</span> 的乘积公式与终值可得

<div class="study-equation">
\[
\begin{aligned}
 dP_t^\lambda&=-[f_t+\lambda_t(g_t-P_t^\lambda)]\,dt+Z_t^\lambda\,dW_t,
       &P_T^\lambda&=g_T,\\
 P_t^\lambda
 &=\mathbb E_t\!\left[\int_t^T \frac{L_s^\lambda}{L_t^\lambda}
              (f_s+\lambda_s g_s)\,ds+\frac{L_T^\lambda}{L_t^\lambda}g_T\right]
 =v^\lambda(t,X_t).
\end{aligned}
\]
</div>

这次伴随变量恰好等于单位生存质量的策略价值。原因在于，给定 <span markdown="0">\((t,x)\)</span> 和未来强度规则，当前生存质量翻倍，后续各项期望收益也一起翻倍。增广价值为 <span markdown="0">\(\ell\,v^\lambda(t,x)\)</span>，它对 <span markdown="0">\(\ell\)</span> 的导数就是 <span markdown="0">\(v^\lambda\)</span>。

定义**停止差** <span markdown="0">\(\Delta^\lambda(t,x)=g(t,x)-v^\lambda(t,x)\)</span>。正值表示立即领取比沿当前强度继续运行更有利，负值则相反。这里比较的是当前策略。以原问题的最优停时为参照时，随时都可以选择立刻停止，所以 <span markdown="0">\(g-U\le0\)</span>。[最优停止篇，式 (10)–(14)、(22)](https://arxiv.org/pdf/2611.36085v2#page=5)

### 停止差也是 DPP 优势率的斜率
{: #gap-as-slope}

假设 <span markdown="0">\(v^\lambda\)</span> 足够光滑。从单位生存质量出发，沿当前强度继续执行，DPP 的评价方程为

<div class="study-equation">
\[
 (\partial_t+\mathcal L)v^\lambda+f+\lambda(g-v^\lambda)=0 .
\]
</div>

把当前一小段的强度改成 <span markdown="0">\(a\)</span>，以后恢复 <span markdown="0">\(\lambda(t,x)\)</span>。每单位时间的停止收益多了 <span markdown="0">\((a-\lambda)g\)</span>，失去的延续价值多了 <span markdown="0">\((a-\lambda)v^\lambda\)</span>。两项相减，正是这个强度动作的优势率。用评价方程消去与 <span markdown="0">\(a\)</span> 无关的部分，得到

<div class="study-equation">
\[
\begin{aligned}
 A_{\mathrm{st}}^\lambda(t,x,a)
   &=(\partial_t+\mathcal L)v^\lambda+f+a(g-v^\lambda)\\
   &=(a-\lambda(t,x))\,\Delta^\lambda(t,x),\\
 \partial_a A_{\mathrm{st}}^\lambda
   &=\Delta^\lambda(t,x)=\frac{1}{\ell}\,\partial_a H
       \qquad (p=v^\lambda(t,x),\ \ell>0).
\end{aligned}
\]
</div>

对照例 1，这里两种动作导数在按生存质量归一化后**逐点相等**。强度改变了 <span markdown="0">\(L\)</span>，却不会改变 <span markdown="0">\(X\)</span>，后续反馈 <span markdown="0">\(\lambda(t,X_t)\)</span> 也不读取 <span markdown="0">\(L\)</span>。因此例 1 中“状态变化又引起未来动作变化”的那一项消失了。接下来的乘积证明直接使用伴随过程，在没有经典空间导数时依然可以比较两条强度策略。

<section class="notice--info" aria-labelledby="stopping-identity">
<h3 id="stopping-identity">命题 2　两种停止强度之间的精确收益差</h3>
<p>以旧强度的停止差评价动作改变，再以新强度产生的生存概率加权，就得到两条策略的收益之差。</p>
</section>

**证明。** 以 <span markdown="0">\(\lambda\)</span> 为旧强度，<span markdown="0">\(\varphi\)</span> 为候选强度。用候选策略的 <span markdown="0">\(L^\varphi\)</span> 乘以旧策略的 <span markdown="0">\(P^\lambda\)</span>。因为 <span markdown="0">\(L^\varphi\)</span> 是有限变差过程，乘积中没有二次变差项。把候选策略的即时收益加回去，漂移恰好化为

<div class="study-equation">
\[
\begin{aligned}
 d(L_t^\varphi P_t^\lambda)
   &+L_t^\varphi(f_t+\varphi_tg_t)\,dt\\
 &=L_t^\varphi(\varphi_t-\lambda_t)(g_t-P_t^\lambda)\,dt
     +L_t^\varphi Z_t^\lambda\,dW_t .
\end{aligned}
\]
</div>

积分取期望。用 <span markdown="0">\(P_T^\lambda=g_T\)</span> 及 <span markdown="0">\(\mathbb E[P_0^\lambda]=\mathcal J_{\rm st}(\lambda)\)</span> 处理两个端点，便有

<div class="study-equation">
\[
 \mathcal J_{\rm st}(\varphi)-\mathcal J_{\rm st}(\lambda)
 =\mathbb E\int_0^T L_t^\varphi(\varphi_t-\lambda_t)
                     \Delta^\lambda(t,X_t)\,dt .
\]
</div>

这个恒等式对有限幅度的替换也成立。旧策略告诉我们哪些时刻提高强度有利，而新策略决定有多少轨迹能活到那些时刻。把右边的生存权重也写成旧策略的，只能在求一阶变分的极限里得到相应公式。[最优停止篇，第 7 页，命题 4.1、式 (21)–(23)](https://arxiv.org/pdf/2611.36085v2#page=7)

### 精确策略迭代，以及阶乘速率的来源

记 <span markdown="0">\(B_M(z)\)</span> 为使 <span markdown="0">\(az\)</span> 在 <span markdown="0">\(a\in[M^{-1},M]\)</span> 上最大的一个动作。引入 <span markdown="0">\(z^+=\max(z,0)\)</span>，<span markdown="0">\(z^-=\max(-z,0)\)</span>，则

<div class="study-equation">
\[
 B_M(z)=\begin{cases}M,&z\ge0,\\ M^{-1},&z&lt;0,\end{cases}
 \qquad F_M(z):=\max_a az=Mz^+-M^{-1}z^- .
\]
</div>

当 <span markdown="0">\(z=0\)</span> 时任一可行强度都最大化，原文选择上端点。令 <span markdown="0">\(\lambda^{n+1}=B_M(\Delta^{\lambda^n})\)</span>，命题 2 右边的乘积逐点非负，所以新收益至少和旧收益一样高。从 DPP 看，同一个 <span markdown="0">\(F_M\)</span> 出现在截断最优价值的方程中。在经典可微处有

<div class="study-equation">
\[
 \partial_t V^M+\mathcal LV^M+f+F_M(g-V^M)=0,\qquad V^M(T,x)=g(T,x).
\]
</div>

从 SMP 看，把线性 BSDE 的驱动优化成 <span markdown="0">\(f+F_M(g-P^*)\)</span>，得到 <span markdown="0">\(P_t^*=V^M(t,X_t)\)</span>。这两条刻画给出同一条截断最优强度。[最优停止篇，引理 3.4、4.5 与定理 4.6](https://arxiv.org/pdf/2611.36085v2#page=8)

**推导阶乘界。** 设 <span markdown="0">\(P_t^n=v^{\lambda^n}(t,X_t)\)</span>，<span markdown="0">\(e_n(t)=P_t^*-P_t^n\ge0\)</span>，<span markdown="0">\(\Delta_t^n=g_t-P_t^n\)</span>，<span markdown="0">\(\Delta_t^*=g_t-P_t^*\)</span>。因为 <span markdown="0">\(a=\lambda_t^{n+1}\)</span> 最大化 <span markdown="0">\(a\Delta_t^n\)</span>，且 <span markdown="0">\(\Delta_t^n-\Delta_t^*=e_n(t)\)</span>，比较两个线性函数值可得

<div class="study-equation">
\[
 0\le F_M(\Delta_t^*)-a\Delta_t^*
       \le (M-M^{-1}) e_n(t).
\]
</div>

将最优 BSDE 与新策略的评价 BSDE 相减，驱动为 <span markdown="0">\(F_M(\Delta_t^*)-a\Delta_t^*-a e_{n+1}(t)\)</span>。乘上强度 <span markdown="0">\(a\)</span> 的积分因子，条件期望中的生存比不超过 1，得 <span markdown="0">\(e_{n+1}(t)\le M\mathbb E_t\int_t^T e_n(s)\,ds\)</span>。迭代 <span markdown="0">\(n\)</span> 次，积分域是 <span markdown="0">\(0&lt;s_1&lt;\cdots&lt;s_n&lt;T\)</span>，其体积恰为 <span markdown="0">\(T^n/n!\)</span>。因此固定 <span markdown="0">\(M\)</span> 时，存在与 <span markdown="0">\(n\)</span> 无关的常数使

<div class="study-equation">
\[
 0\le V^M-\mathcal J_{\rm st}(\lambda^n)
       \le C\,\frac{(MT)^n}{n!}.
\]
</div>

这给出了精确评价、精确贪心这一理想迭代的价值误差。原文还证明相应强度收敛到一个截断最优强度。学习得到的近似停止差可能在零点附近给错符号，需要另一个误差论证。[最优停止篇，定理 4.6 及第 21–22 页的证明](https://arxiv.org/pdf/2611.36085v2#page=21)

### 从轨迹学习停止差，符号判错会损失多少？

沿当前策略记 <span markdown="0">\(\Delta_t^\lambda=\Delta^\lambda(t,X_t)\)</span>。生存概率给出拟合停止差时的自然权重，定义

<div class="study-equation">
\[
 \mathcal S_\lambda(\theta)=\tfrac12\mathbb E\int_0^T
       L_t^\lambda\big(h_\theta(t,X_t)-\Delta_t^\lambda\big)^2dt .
\]
</div>

令 <span markdown="0">\(\varphi=\lambda+\varepsilon\beta\)</span>，把命题 2 除以 <span markdown="0">\(\varepsilon\)</span> 后取极限，就能用可观测的收益变化替代损失梯度中的未知项

<div class="study-equation">
\[
\begin{aligned}
 D\mathcal J_{\rm st}(\lambda)[\beta]
 &=\mathbb E\int_0^T L_t^\lambda\beta_t\Delta_t^\lambda\,dt,\\
 \partial_{\theta_j}\mathcal S_\lambda
 &=\mathbb E\int_0^T L_t^\lambda h_\theta\,\partial_{\theta_j}h_\theta\,dt
       -D\mathcal J_{\rm st}(\lambda)[\partial_{\theta_j}h_\theta].
\end{aligned}
\]
</div>

最后一项仍可用收益差商近似。现在固定一批完整的 <span markdown="0">\(X,f,g\)</span> 路径，把候选强度代入指数生存权重，重算加权收益即可。与第一篇相比，每次扰动都能重用原来的状态轨迹。这个便利来自物理状态独立于停止强度，任何利用这一结构的算法都能受益。若历史数据在实际停止时就中断，后半段路径缺失，直接重算会有困难。[最优停止篇，式 (27)–(29)](https://arxiv.org/pdf/2611.36085v2#page=9)

这里也能看出 SMP 证明对正则性的要求。<span markdown="0">\(d(L^\varphi P^\lambda)\)</span> 可由伴随方程直接计算，无须先对 <span markdown="0">\(\Delta^\lambda(t,x)\)</span> 求时空导数。作者在注 5.6 比较了另一种直接对停止差构造鞅的做法，指出该做法可能需要 <span markdown="0">\(\Delta^\lambda\in C^{1,2}\)</span>，而上述加权回归只用到相应的可积性。到了下一节搜索执行阈值时，作者又使用了鞅方法。[最优停止篇，注 5.5–5.6](https://arxiv.org/pdf/2611.36085v2#page=11)

设 <span markdown="0">\(h_n\)</span> 是第 <span markdown="0">\(n\)</span> 轮的近似停止差。作者用 <span markdown="0">\(\lambda^{n+1}=(1-\rho_n)\lambda^n+\rho_n B_M(h_n)\)</span> 做松弛更新。为了看清判错符号有什么后果，记当前真实停止差为 <span markdown="0">\(\Delta\)</span>，估计为 <span markdown="0">\(h\)</span>。以单位生存质量计，选错端点损失的即时改进量满足

<div class="study-equation">
\[
 0\le [B_M(\Delta)-B_M(h)]\Delta
       \le (M-M^{-1})\,|h-\Delta| .
\]
</div>

选同一端点时损失为零。选错时，两个强度相差 <span markdown="0">\(M-M^{-1}\)</span>，而 <span markdown="0">\(|\Delta|\le |h-\Delta|\)</span>。于是离边界很近时，即使判断错了，损失也可能很小。反过来，远离边界的少量误判可能很贵。这说明只看停止与继续的分类准确率，容易错过真正影响收益的误差。

将所有时刻还能取得的一阶改进量按生存概率加权，得到

<div class="study-equation">
\[
 R_M(\lambda)=\mathbb E\int_0^T L_t^\lambda
 \big[(M-\lambda_t)(\Delta_t^\lambda)^+
     +(\lambda_t-M^{-1})(\Delta_t^\lambda)^-\big]dt .
\]
</div>

取最优候选策略代入命题 2，并用 <span markdown="0">\(L_t^\varphi/L_t^\lambda\le e^{MT}\)</span>，得 <span markdown="0">\(0\le V^M-\mathcal J_{\rm st}(\lambda)\le e^{MT}R_M(\lambda)\)</span>。原文定理 5.1 在 <span markdown="0">\(0&lt;\rho_n\le1\)</span>、<span markdown="0">\(\sum_n\rho_n=\infty\)</span>、<span markdown="0">\(\sum_n\rho_n\sqrt{\mathcal S_{\lambda^n}(\theta_n)}&lt;\infty\)</span> 下，证明 <span markdown="0">\(R_M(\lambda^n)\to0\)</span>、<span markdown="0">\(\mathcal J_{\rm st}(\lambda^n)\to V^M\)</span>。这是带近似误差的收敛结果，精确迭代的阶乘界不能直接当作神经网络的训练速率。增大 <span markdown="0">\(M\)</span> 会收紧上一节的截断误差，同时放大这里的误差上界；两个极限需要分开读。[最优停止篇，第 9–10 页，定理 5.1](https://arxiv.org/pdf/2611.36085v2#page=10)

## 六、怎样把随机停止强度还原成可以执行的停时？
{: #brownian}

部署到原问题时，还差一个信息条件。指数随机数 <span markdown="0">\(\xi\)</span> 来自布朗系统之外，<span markdown="0">\(\tau_\xi^\lambda\)</span> 使用了这份额外随机性。原任务却要求一个仅依赖已见路径的停止规则。第二篇给出了两种理解这一步的方式。

**已知精确停止差时，用首次击中。** 令 <span markdown="0">\(\tau_{\rm hit}=\inf\{t:\Delta^\lambda(t,X_t)\ge0\}\wedge T\)</span>。对 <span markdown="0">\(P^\lambda\)</span> 从 0 到 <span markdown="0">\(\tau_{\rm hit}\)</span> 积分取期望，加回这段运行收益，可得

<div class="study-equation">
\[
 J_{\rm stop}(\tau_{\rm hit})-\mathcal J_{\rm st}(\lambda)
 =\mathbb E\!\left[
   \Delta^\lambda_{\tau_{\rm hit}}
      -\int_0^{\tau_{\rm hit}}\lambda_t\Delta^\lambda_t\,dt\right]\ge0 .
\]
</div>

因为击中前差距为负，击中时差距非负，若一直未击中则终端差距为零。这条保证针对当前策略的**真停止差**；把拟合出的 <span markdown="0">\(h_n\)</span> 直接代入击中规则，会多出边界误判的问题。[最优停止篇，第 8 页，引理 4.3 与推论 4.4](https://arxiv.org/pdf/2611.36085v2#page=8)

**已经学到强度时，用确定阈值。** 固定 <span markdown="0">\(\lambda\)</span>，回到指数混合公式。任一固定阈值 <span markdown="0">\(y\)</span> 都给出原布朗信息下的停时，而 <span markdown="0">\(\sup_y Q^\lambda(y)\)</span> 至少等于这些阈值收益的加权平均。若选出的 <span markdown="0">\(\hat y\)</span> 距离阈值族内最优收益至多 <span markdown="0">\(\varepsilon_y\)</span>，则原停止问题的次优性可分解为

<div class="study-equation">
\[
\begin{aligned}
 J_{\rm stop}(\tau_{\hat y}^\lambda)&\ge\mathcal J_{\rm st}(\lambda)-\varepsilon_y,\\
 0\le V-J_{\rm stop}(\tau_{\hat y}^\lambda)
 &\le \varepsilon_M+e^{MT}R_M(\lambda)+\varepsilon_y .
\end{aligned}
\]
</div>

三项依次来自限制强度、学习强度和搜索阈值。原文式 (33)–(34) 假设阈值最大值能取到，选择该最大点时 <span markdown="0">\(\varepsilon_y=0\)</span>。实际跑有限次梯度上升，能达到多小的 <span markdown="0">\(\varepsilon_y\)</span> 仍取决于阈值优化本身。[最优停止篇，第 10 页，式 (32)–(34)](https://arxiv.org/pdf/2611.36085v2#page=10)

**例 2（强度仍有误差，固定阈值已恢复最优停时）。** 令 <span markdown="0">\(f=1,\ g=0\)</span>，每多存活一单位时间就多得一单位收益。显然 <span markdown="0">\(\tau^*=T\)</span>，从 <span markdown="0">\(t\)</span> 开始的最优价值为 <span markdown="0">\(T-t\)</span>。常强度 <span markdown="0">\(a>0\)</span> 的策略价值由生存概率直接积分得到

<div class="study-equation">
\[
 v^a(t)=\int_t^T e^{-a(s-t)}\,ds
       =\frac{1-e^{-a(T-t)}}a,\qquad \Delta^a(t)=-v^a(t)&lt;0\quad(t&lt;T).
\]
</div>

所以精确贪心选下端点 <span markdown="0">\(a=M^{-1}\)</span>。此时截断价值低于 <span markdown="0">\(T-t\)</span>，因为指数时钟仍可能提前响。若在起始时刻 0 固定阈值 <span markdown="0">\(y\ge T/M\)</span>，累计强度在到期前一直达不到它，因而 <span markdown="0">\(\tau_y=T\)</span>，已拿到原问题的全部收益。反随机化可以实际提高表现。

### 哪里又用到了鞅学习？

若 <span markdown="0">\(g\)</span> 足够光滑，令 <span markdown="0">\(\mu=f+(\partial_t+\mathcal L)g\)</span>。这正是累计收益过程 <span markdown="0">\(\Phi\)</span> 的漂移，<span markdown="0">\(\Phi_t-\int_0^t\mu(s,X_s)\,ds\)</span> 是鞅。对有界停时取期望，再用 <span markdown="0">\(z=A_t^\lambda\)</span> 作时间替换，得到下列积分表示。对几乎处处的阈值求导可得第二行

<div class="study-equation">
\[
\begin{aligned}
 Q^\lambda(y)&=\mathbb E\Phi_0+
   \int_0^y \mathbb E\!\left[
       \mathbf 1_{\{z&lt;A_T^\lambda\}}
       \frac{\mu(\tau_z^\lambda,X_{\tau_z^\lambda})}
            {\lambda(\tau_z^\lambda,X_{\tau_z^\lambda})}\right]dz,\\
 \frac{d}{dy}Q^\lambda(y)&=\mathbb E\!\left[
       \mathbf 1_{\{y&lt;A_T^\lambda\}}
       \frac{\mu(\tau_y^\lambda,X_{\tau_y^\lambda})}
            {\lambda(\tau_y^\lambda,X_{\tau_y^\lambda})}\right].
\end{aligned}
\]
</div>

在例 2 中 <span markdown="0">\(Q^a(y)=\min(y/a,T)\)</span>，在 <span markdown="0">\(y=aT\)</span> 确有折点。未知模型下，作者从轨迹拟合 <span markdown="0">\(\mu_\omega\)</span>，要求对可预测测试过程 <span markdown="0">\(\eta\)</span> 满足鞅正交条件

<div class="study-equation">
\[
 \mathbb E\int_0^T\eta_t\big[d\Phi_t-\mu_\omega(t,X_t)\,dt\big]=0 .
\]
</div>

算法选用 <span markdown="0">\(\nabla_\omega\mu_\omega\)</span> 作测试过程，再将估计漂移代入阈值梯度做上升。这一环节沿用了 Jia 与 Zhou 的鞅学习方法。整套算法中，SMP 给出该学的停止差，鞅正交条件给出优化阈值所需的收益漂移，两者各解一个可观测性问题。[最优停止篇，第 11–13 页，引理 5.4 与算法 1](https://arxiv.org/pdf/2611.36085v2#page=11) · [Jia 与 Zhou，基于鞅的连续时间策略评价](https://jmlr.org/papers/v23/21-0947.html)

### 两个停止实验分别检验了什么？

美式看跌期权的立即行权收益是 <span markdown="0">\(g(t,x)=e^{-rt}(K-x)^+\)</span>。在 <span markdown="0">\(x=K\)</span> 有折点，而阈值梯度涉及 <span markdown="0">\(g\)</span> 的导数。原文在学习时采用平滑收益

<div class="study-equation">
\[
 g_\epsilon(t,x)=e^{-rt}\epsilon\log\!\left(1+\exp((K-x)/\epsilon)\right).
\]
</div>

因为 <span markdown="0">\(0\le g_\epsilon-g\le\epsilon\log2\)</span>，对任一停时期望后再取上确界，最优价值的平滑误差也至多为 <span markdown="0">\(\epsilon\log2\)</span>。实验取 <span markdown="0">\(T=1\)</span>、<span markdown="0">\(K=100\)</span>、<span markdown="0">\(r=0.05\)</span>、<span markdown="0">\(\sigma=0.20\)</span>、<span markdown="0">\(M=100\)</span> 和 <span markdown="0">\(\epsilon=2\)</span>。学习后用 1,024 条独立轨迹和**原始未平滑的收益**估值，与有限差分基准比较。读图 1–2 时，这个设置区分了训练时借用的光滑性与真正评估的金融目标。[最优停止篇，第 13–15 页，式 (39)–(42)、图 1–2](https://arxiv.org/pdf/2611.36085v2#page=14)

五维首次变点检测实验则检验多维状态。各坐标 <span markdown="0">\(x_i\)</span> 是第 <span markdown="0">\(i\)</span> 个变点已发生的后验概率。在该模型中，至少一个变点已发生的后验概率为 <span markdown="0">\(q(x)=1-\prod_{i=1}^5(1-x_i)\)</span>。立刻报警得到 <span markdown="0">\(g=q\)</span>，继续等待按 <span markdown="0">\(f=-cq\)</span> 累积延迟代价。作者用 4,096 条独立轨迹评估学到的布朗停时，在 <span markdown="0">\(M\in\{5,10,20,50,100\}\)</span> 上与变分不等式的有限差分解比较。图 3 中报告的价值随 <span markdown="0">\(M\)</span> 增大总体接近基准，这是这些参数和样本下的观测。[最优停止篇，第 15–17 页，式 (43) 与图 3](https://arxiv.org/pdf/2611.36085v2#page=16)

## 七、什么时候值得用 SMP 做强化学习？
{: #comparison}

“动作怎样选”和“梯度怎样推导”是两个问题。随机或确定，描述给定状态后怎样选动作。DPP 和 SMP 则提供了推导梯度的两种办法。下表前两行都从固定策略的评价 PDE 求导，后两行处理同一个确定性反馈目标。

| 梯度路线 | 参数改变什么 | 策略更新使用的量 | 从轨迹中怎样取得 |
| --- | --- | --- | --- |
| 随机策略梯度（Jia–Zhou） | 给定状态下各动作的概率 | 策略得分乘以熵调整后的收益信号 | 用已知策略密度计算得分，以采样的奖励与价值增量或学到的小 q 估计信号 |
| 确定性策略梯度（Cheng–Guo–Zhang） | 固定状态处的反馈动作 | 策略参数偏导与优势率的动作偏导配对 | 在目标动作附近探索，用轨迹学习优势率，再对动作求导 |
| SMP 策略梯度（Bo–Huang–Wang） | 实际施加的整条动作过程，包括状态变化引起的反馈响应 | 动作全变分与开环 Hamiltonian 的动作偏导配对 | 用受控扰动的整段成本差学习 Hamiltonian 梯度，用配对轨迹估计状态敏感度 |

**有了 SMP，强化学习还要解决什么？** 如果知道动力学和成本，就可以沿状态轨迹求解伴随 BSDE，再由 <span markdown="0">\(H_a\)</span> 计算策略梯度。模型未知时，连 <span markdown="0">\(b_a\)</span> 和 <span markdown="0">\(\sigma_a\)</span> 都无法直接代入。第一篇用总成本对不同扰动的响应，估计这些未知量在 <span markdown="0">\(H_a\)</span> 中的合成效果。伴随方程告诉我们该学什么，扰动实验提供训练数据。

### 随机探索和停止强度有什么关系？

Wang、Zariphopoulou 与 Zhou 的探索控制直接优化动作分布，以熵奖励鼓励探索。连续控制篇的目标保留确定性反馈，训练时通过扰动收集数据。对最优停止，Dong 研究了带正则的强度。Dai、Sun、Xu 与 Zhou 从障碍问题的罚函数近似出发，令“停或继续”按 Bernoulli 分布选择。若 <span markdown="0">\(d=g-v\)</span> 表示相应正则化问题中的收益差，<span markdown="0">\(K\)</span> 为罚参数、<span markdown="0">\(\gamma>0\)</span> 为温度，Dai 等的局部改进满足

<div class="study-equation">
\[
\begin{aligned}
 p^*&=\underset{0\le p\le1}{\arg\max}
     \{Kp\,d-\gamma[p\log p+(1-p)\log(1-p)]\}\\
    &=\frac{1}{1+\exp(-Kd/\gamma)} .
\end{aligned}
\]
</div>

此处的停止强度是 <span markdown="0">\(Kp^*\)</span>。Bo 等的截断问题里，局部目标是线性的 <span markdown="0">\(a\Delta^\lambda\)</span>，故可选端点 <span markdown="0">\(M\)</span> 或 <span markdown="0">\(M^{-1}\)</span>。两种写法都把即时收益同延续价值做差，但各自的价值函数由不同的目标决定。Bo 等使用指数时钟是为了把停时写成强度控制，随后还会从该时钟的阈值族中选出一个纯停时。[Wang、Zariphopoulou 与 Zhou，探索控制](https://jmlr.org/papers/v21/19-144.html) · [Dong，随机化最优停止](https://doi.org/10.1137/22M1516725) · [Dai、Sun、Xu 与 Zhou，第 2.3 节](https://arxiv.org/html/2408.09242v3#S2.SS3)

### 从手头的数据判断

**能重复实验，成本只在结束时结算。** 第一篇的 SMP 方法值得考虑。多次扰动能提供方向导数信息，梯度场的拟合误差还可以直接用来估计策略梯度误差。实践中的限制是能否按基准动作施加扰动，能否用相同的噪声生成配对轨迹，以及每轮能承受多少次完整实验。[连续控制篇，算法 1](https://arxiv.org/pdf/2609.38745v2#page=11) · [作者对计算效率的讨论](https://arxiv.org/pdf/2609.38745v2#page=17)

**能观测沿途收益，手头有覆盖目标动作邻域的行为轨迹。** 可以利用短窗口的鞅条件估计价值与优势率。若目标是确定性反馈，需要检验动作导数估得是否准确。如果目标是带熵的动作分布，随机策略梯度直接对应这个优化问题。仅凭第一篇给出的收敛定理，无法判定哪一种方法需要更少样本。

**能看到完整路径，只需决定何时结束。** 第二篇最有用的结论是把局部的停止差变成一条精确的整段收益比较公式。DPP 说明停止差为何是优势率的斜率，SMP 说明怎样把它和新策略的生存概率配对。第一篇的梯度趋零只保证参数意义下的一阶平稳性。第二篇能进一步证明截断问题的价值收敛到全局最优，靠的是强度的线性结构和精确收益差公式。
