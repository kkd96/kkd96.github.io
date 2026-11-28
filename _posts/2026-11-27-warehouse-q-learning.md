---
title: "仓库机器人为什么宁可多走两步？用动画看懂 Q-learning"
date: 2026-11-27
lang: zh-CN
permalink: /blog/warehouse-q-learning/
categories: [blog]
reading_pdf: /files/warehouse-q-learning/reading-notes.pdf
animation_anchor: training-animation
excerpt: "看机器人用表格型 Q-learning 从零训练：逐步更新动作价值，拖动回合检查路线，再用最短路算法核验它学到的配送策略。"
author_profile: false
read_time: false
comments: false
share: false
related: false
show_pagination: false
---

拣货机器人从出发点到交货口，沿直道走 5 格就到。直道上却有两个繁忙的交叉口，每次进入都要花 4 个时间单位。机器人最初只知道哪些相邻格子可以走，每走一步，才观察到这一步用了多久。经过多次配送，它能学会什么时候值得绕路吗？

机器人用的是 **Watkins 与 Dayan（1992 *Machine Learning*）的表格型 Q-learning（Q 学习）**。它给每个可行的“格子、方向”组合维护一个数，每走一步就改一次表。训练完毕，从起点逐格选 Q 值最大的方向，直到交货口，就读出了学到的路线。最后才用已知全部通行代价的 Dijkstra 算法核验答案。[Q-learning 原文，§2](https://doi.org/10.1007/BF00992698)

[看训练动画](#training-animation) · [拖动回合看 Q 表和路线](#training-replay) · [看两条路线同时出发](#animation)

<figure id="training-animation">
  <video controls playsinline preload="metadata" width="1280" height="720" style="display:block;width:100%;height:auto;border-radius:6px" poster="/files/warehouse-q-learning/warehouse-training-poster.jpg" aria-label="表格型 Q-learning 训练实录：一次探索如何更新起点 Q 表，240 回合训练耗时如何变化，以及冻结策略得到的路线">
    <source src="/files/warehouse-q-learning/warehouse-training.mp4" type="video/mp4">
    <a href="/files/warehouse-q-learning/warehouse-training.mp4">打开训练动画</a>
  </video>
  <figcaption>训练实录（中文无声）。先看一个 Q 表单元被改写，再看训练耗时和冻结策略的变化。每个点和每条路线都来自同一次训练记录，随机种子为 42。</figcaption>
</figure>

[下载训练动画 MP4](/files/warehouse-q-learning/warehouse-training.mp4) · [图文版 PDF](/files/warehouse-q-learning/reading-notes.pdf) · [下载训练模型、动画和回放源码](/files/warehouse-q-learning/warehouse-q-learning-source.zip)

## 在这个仓库里，什么算一次好的配送？

这是一个 4 行、6 列的教学模型。状态是机器人所在的格子，动作是在上、右、下、左四个方向中选一个可走的方向。货架和边界挡住的方向不能选。进入普通格或交货口花 1 个时间单位，进入橙色拥堵格花 4 个；到达交货口，本次配送随即结束。拥堵代价固定，因此可以独立核验学到的路线。

把一步奖励设为这一步耗时的相反数，令折扣因子 <span markdown="0">\(\gamma=1\)</span>。这样一趟配送的总奖励就是总耗时的相反数。走直道时，3 个普通目的格和 2 个拥堵格合计耗时 <span markdown="0">\(3+2\times4=11\)</span>。如果先上移一格，沿上方通道向右走五格，再下移到交货口，全程都是普通通行代价，耗时 <span markdown="0">\(1+5+1=7\)</span>。这两笔账给了读者一个核对标准，训练程序只从逐步收到的奖励更新。

## 生成路线的算法怎么运行？

**先初始化。** 把所有可行格子–动作对的 <span markdown="0">\(Q(s,a)\)</span> 设为 0。以后每走一步，环境告诉机器人抵达了哪一格，以及刚才花了多久。奖励 <span markdown="0">\(r\)</span> 是这一步耗时的相反数，所以两个 Q 值都是负数时，**较接近零的动作更受偏好**。

**每一步选动作并改表。** 在第 <span markdown="0">\(k\)</span> 回合，以概率 <span markdown="0">\(\varepsilon_k=\max\{0.05,\,0.5\times0.98^{k-1}\}\)</span> 在合法方向中均匀抽一个动作，其余时候选当前 Q 值最大的方向。训练中并列最大时随机选。执行动作、收到 <span markdown="0">\((s',r)\)</span> 后，只改刚执行的 <span markdown="0">\((s,a)\)</span>。把即时奖励与下一格当前最高的 Q 值相加，作为本次更新的目标：

<div class="study-equation">
\[
\begin{aligned}
y &=
\begin{cases}
r, & s' \text{ 为交货口},\\
r+\gamma\max_{a'\in A(s')}Q(s',a'), & \text{其他情况},
\end{cases}\\
Q(s,a)&\leftarrow Q(s,a)+\alpha\,[y-Q(s,a)] .
\end{aligned}
\]
</div>

本例取 <span markdown="0">\(\alpha=0.5\)</span>、<span markdown="0">\(\gamma=1\)</span>。即使这一步是随机探索选的，更新目标仍看下一格的**最佳可行动作**。下面是本例实现的训练循环伪代码，其中 <span markdown="0">\(A(s)\)</span> 为环境在当前格允许的方向集合。

~~~text
Q[s, a] = 0 for every legal (s, a)
for k = 1, ..., 240:
    s = START
    while s != GOAL:
        a = epsilon_greedy(Q, s, epsilon[k])
        next_s, reward = environment.step(s, a)
        future = 0
        if next_s != GOAL:
            future = max(Q[next_s, b] for b in A(next_s))
        Q[s, a] += 0.5 * (reward + future - Q[s, a])
        s = next_s
    save_snapshot(Q)
~~~

到达交货口就结束一趟配送，下一回合回到起点，**保留刚学到的整张表**。本次 240 回合共从环境取得 2,176 次转移，也就做了 2,176 次单元更新。

**动画里的一次真实更新。** 第 2 回合第 61 步，机器人又回到了起点。此时向上、向右、向下的旧 Q 值分别为 <span markdown="0">\(-1.25,-3.50,-1.00\)</span>。若只按当前估计，它会向下。这一步恰好走了概率为 <span markdown="0">\(0.49\)</span> 的探索分支，抽到向右。进入拥堵格得到奖励 <span markdown="0">\(-4\)</span>，右邻格的最高 Q 值已经是 <span markdown="0">\(-1\)</span>。于是目标 <span markdown="0">\(y=-4+(-1)=-5\)</span>，起点向右的估计从 <span markdown="0">\(-3.50\)</span> 更新为 <span markdown="0">\(-3.50+0.5[-5-(-3.50)]=-4.25\)</span>。右邻格以往学到的代价，就这样影响了起点现在的选择。

## 拖动回合，看机器人当时会走哪条路
{: #training-replay}

每一个回合结束后都保存了一张 Q 表。拖动滑块会重放当时的**冻结策略**：从起点重新出发，关闭探索，每步选当前表里的最大值。评估时如果并列，固定按上、右、下、左的顺序选。在这个确定性仓库里，一旦回到同一格，冻结策略就会重复原来的动作，所以回放在首次重复处标出循环。

{% include warehouse-training-replay.html %}

| 训练到第几回合 | 这趟带探索的配送耗时 | 回合末关闭探索，再送一趟 |
|---|---:|---|
| 1 | 16 | 陷入循环，未到达 |
| 5 | 61 | 首次读出耗时 7 的最优路线 |
| 20 | 7 | 耗时 10，经过一个拥堵格 |
| 23 | 11 | 陷入循环，未到达 |
| 24 | 15 | 耗时 7，全程绕开拥堵格 |
| 240 | 7 | 耗时 7，全程绕开拥堵格 |

第 5 和第 20 回合特别值得对照。第 5 回合配送时仍在探索、沿途还在更新，花了 61 个时间单位。配送结束后用固定表再走，却已经能走出耗时 7 的路线。第 20 回合恰好相反：这是**训练轨迹**首次以耗时 7 完成配送，但回合末起点“向右”的估计（约 <span markdown="0">\(-6.747\)</span>）仍略高于“向上”（约 <span markdown="0">\(-6.792\)</span>）。关闭探索会先向右，付出一次拥堵代价，总耗时为 10。

在这次固定种子的运行中，**从第 24 回合末到第 240 回合末**，每张冻结表都能从起点读出最优路线。带探索的训练耗时仍会上下波动。前 20 回合平均为 28.55，最后 20 回合平均为 7.20。第 24 回合是用种子 42 对起点路线逐回合复核的结果。换一个随机种子，稳定下来的回合数也可能改变。

## 学到的路线为什么比直行更快？

第 240 回合结束时，起点向上、向右、向下的 Q 值约为 <span markdown="0">\(-7.00,-9.92,-8.82\)</span>。机器人先选向上，在下一格再查那一行的最佳动作，最后得到 **向上 1 格、向右 5 格、向下 1 格**。起点“向右”的 Q 值允许之后改道，和从头到尾向右直行的总奖励 <span markdown="0">\(-11\)</span> 比较的是两个决策。

<figure id="animation">
  <video controls playsinline preload="metadata" width="1280" height="720" style="display:block;width:100%;height:auto;border-radius:6px" poster="/files/warehouse-q-learning/warehouse-poster.jpg" aria-label="仓库机器人 Q-learning 动画，展示一次动作价值更新和学习后的两条路线对照">
    <source src="/files/warehouse-q-learning/warehouse-q-learning.mp4" type="video/mp4">
    <a href="/files/warehouse-q-learning/warehouse-q-learning.mp4">打开 MP4 动画</a>
  </video>
  <figcaption>无声动画，含中文说明。先看机器人走进拥堵格后怎样更新一个数，再比较两次冻结策略的配送路线。最后把学得的路线与直行方案放在一起。</figcaption>
</figure>

原路线动画还保留了另一次更新：第 2 回合第 5 步，“从起点向右”的旧值和右邻格的最高估计都是 0，收到 <span markdown="0">\(-4\)</span> 后旧值先变为 <span markdown="0">\(-2\)</span>。把它和训练动画的第 61 步放在一起看，就能看到同一张表怎样积累经验。最终学得的路线耗时 7。直行经过两个拥堵格，5 步却耗时 11。把完整地图交给 Dijkstra 最短路算法，得到同一条耗时 7 的路线。[下载路线对照动画 MP4](/files/warehouse-q-learning/warehouse-q-learning.mp4)

## 自己重放这个例子

动画制作参考了 zeta2（2026）的 Manim 入门教程，两段影片和逐回合回放都读取训练程序保存的记录。下载并解压源码，在同一目录下运行下列命令。第一条只需 Python 标准库，会训练并打印贪心路线和最短路基准。后面三条在安装中文字体的 Python 3.12 虚拟环境中运行，分别安装 Manim 和渲染两段影片。[模型、场景及回放源码 ZIP](/files/warehouse-q-learning/warehouse-q-learning-source.zip) · [zeta2 的 Manim 入门指南](https://mathzeta2.github.io/2026/11/13/manim-beginner-guide/) · [Manim Community 文档](https://docs.manim.community/en/stable/)

~~~bash
python warehouse_model.py
python -m pip install manim==0.19.2
python -m manim -qm warehouse_training_scene.py WarehouseTraining
python -m manim -qm warehouse_scene.py WarehouseQLearning
~~~

这个例子的时间随动作一步步推进。如果把决策间隔不断缩短，能否继续把每一步抽出的动作当成连续时间策略的执行？这正是这个系列前一篇文章讨论的问题。[每一步都抽一个动作，能走出连续时间的松弛轨迹吗？](/blog/mixed-policies-relaxed-controls/)
