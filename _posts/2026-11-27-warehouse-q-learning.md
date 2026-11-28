---
title: "仓库机器人为什么宁可多走两步？用动画看懂 Q-learning"
date: 2026-11-27
lang: zh-CN
permalink: /blog/warehouse-q-learning/
categories: [blog]
reading_pdf: /files/warehouse-q-learning/reading-notes.pdf
animation_anchor: animation
excerpt: "一条路走 5 步，另一条走 7 步，哪条先到？跟随一次真实的 Q 值更新，观察机器人如何从配送记录中学会绕开拥堵，再用最短路算法核验结果。"
author_profile: false
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

拣货机器人从出发点到交货口，沿直道走 5 格就到。直道上却有两个繁忙的交叉口，每次进入都要花 4 个时间单位。机器人最初只知道哪些相邻格子可以走，每走一步，才观察到这一步用了多久。经过多次配送，它能学会什么时候值得绕路吗？

<figure id="animation">
  <video controls playsinline preload="metadata" width="1280" height="720" style="display:block;width:100%;height:auto;border-radius:6px" poster="/files/warehouse-q-learning/warehouse-poster.jpg" aria-label="仓库机器人 Q-learning 动画，展示一次动作价值更新和学习后的两条路线对照">
    <source src="/files/warehouse-q-learning/warehouse-q-learning.mp4" type="video/mp4">
    <a href="/files/warehouse-q-learning/warehouse-q-learning.mp4">打开 MP4 动画</a>
  </video>
  <figcaption>无声动画，含中文说明。先看机器人走进拥堵格后怎样更新一个数，再比较两次冻结策略的配送路线。最后把学得的路线与直行方案放在一起。</figcaption>
</figure>

[下载动画 MP4](/files/warehouse-q-learning/warehouse-q-learning.mp4) · [图文版 PDF](/files/warehouse-q-learning/reading-notes.pdf) · [下载模型与动画源码](/files/warehouse-q-learning/warehouse-q-learning-source.zip)

## 在这个仓库里，什么算一次好的配送？

这是一个 4 行、6 列的教学模型。状态是机器人所在的格子，动作是在上、右、下、左四个方向中选一个可走的方向。货架和边界挡住的方向不能选。进入普通格或交货口花 1 个时间单位，进入橙色拥堵格花 4 个；到达交货口，本次配送随即结束。拥堵代价固定，因此可以独立核验学到的路线。

把一步奖励设为这一步耗时的相反数，令折扣因子 <span markdown="0">\(\gamma=1\)</span>。这样一趟配送的总奖励就是总耗时的相反数。走直道时，3 个普通目的格和 2 个拥堵格合计耗时 <span markdown="0">\(3+2\times4=11\)</span>。如果先上移一格，沿上方通道向右走五格，再下移到交货口，全程都是普通通行代价，耗时 <span markdown="0">\(1+5+1=7\)</span>。这两笔账给了读者一个核对标准，训练程序只从逐步收到的奖励更新。

## 一次受阻的经历，怎样改变下一次决策？

对每个可行的“格子与方向”组合，机器人存一个数 <span markdown="0">\(Q(s,a)\)</span>，估计从这里走这一步、以后尽量选好动作能得到多少累计奖励。遇到一个新的转移，就用实际奖励和下一格目前最好的估计来修正它。Watkins 与 Dayan（1992 *Machine Learning*）研究了这种表格型 Q-learning 更新。[论文原文](https://doi.org/10.1007/BF00992698)

<div class="study-equation">
\[
\begin{aligned}
y &= r+\gamma\max_{a'}Q(s',a'),\\
Q_{\mathrm{new}}(s,a)
&= Q_{\mathrm{old}}(s,a)+\alpha\bigl[y-Q_{\mathrm{old}}(s,a)\bigr].
\end{aligned}
\]
</div>

这里的 <span markdown="0">\(y\)</span> 是这次更新的目标，<span markdown="0">\(\alpha\)</span> 决定新经验占多大权重；到达交货口时，后续价值取零。动画里的数字来自**第 2 回合第 5 步**。机器人这时回到了出发点，向右进入拥堵格，即时奖励为 <span markdown="0">\(-4\)</span>。更新前，“从起点向右”的数值为 0，下一格的最高估计也是 0。取 <span markdown="0">\(\alpha=0.5\)</span>，这一步就把估计从 0 改为 <span markdown="0">\(0+0.5[(-4+0)-0]=-2\)</span>。

一次更新只改动表里的这一项。它还不能告诉机器人上方的整条通道是否更快。随着不同格子被重复访问，靠近交货口的经验也会通过下一格的估计逐步传回起点。

## 训练时怎么走，学完以后怎么走？

每一回合都从同一个起点出发。训练时，机器人以概率 <span markdown="0">\(\varepsilon\)</span> 在可行方向中均匀抽一个动作，其余时候选当前 Q 值最大的方向。所有初始 Q 值均为零，并列最大时随机选。本文固定随机种子 42，训练 240 回合。第 <span markdown="0">\(k\)</span> 回合使用 <span markdown="0">\(\varepsilon_k=\max\{0.05,\,0.5\times0.98^{k-1}\}\)</span>，所以训练后期仍有尝试其他方向的机会。

动画比较策略时使用了另一种操作：在某个回合结束时**冻结 Q 表**，从起点重新出发，关闭探索，只选最大 Q 值的方向；若并列，按上、右、下、左的固定顺序选。这样可以比较两个训练时点各自学会了什么。

| 从同一起点出发 | 步数 | 进入拥堵格的次数 | 总耗时 |
|---|---:|---:|---:|
| 沿直道向右 | 5 | 2 | 11 |
| 用第 20 回合末的 Q 表评估 | 7 | 1 | 10 |
| 用第 240 回合末的 Q 表评估 | 7 | 0 | 7 |

最值得对照的是最后两行。两次都走了 7 步，区别只在绕行开始的时机：第 20 回合学到的策略先向右，已经付过一次拥堵代价才转向上方；第 240 回合学到的策略在起点就向上。它省下的 3 个时间单位，正好是把一次耗时 4 的通行替换成耗时 1 的通行。

还有一个办法检查结果：把完整地图和代价交给 Dijkstra 最短路算法。它独立算出同一条耗时 7 的路线。若直接统计**训练轨迹**，最后 20 回合平均耗时为 7.20，因为训练时仍可能探索。表里的 7 则是固定策略在关闭探索后实际执行一趟的耗时。

## 自己重放这个例子

动画制作参考了 zeta2（2026）的 Manim 入门教程。教程用逐帧变化的割线展示导数，这里把每次移动和更新都绑定到训练程序保存的一条记录。改变种子或通行代价后，可以重新运行模型，观察学习过程和最终路线怎样改变。[zeta2 的 Manim 入门指南](https://mathzeta2.github.io/2026/11/13/manim-beginner-guide/) · [Manim Community 文档](https://docs.manim.community/en/stable/)

下载并解压源码，在包含两个 Python 文件的目录下运行。第一条命令只需 Python 标准库，会打印学得的路线和最短路基准。要重新渲染影片，可在 Python 3.12 的虚拟环境中运行后两条命令。

~~~bash
python warehouse_model.py
python -m pip install manim==0.19.2
python -m manim -qm warehouse_scene.py WarehouseQLearning
~~~

这个例子的时间随动作一步步推进。如果把决策间隔不断缩短，能否继续把每一步抽出的动作当成连续时间策略的执行？这正是这个系列前一篇文章讨论的问题。[每一步都抽一个动作，能走出连续时间的松弛轨迹吗？](/blog/mixed-policies-relaxed-controls/)
