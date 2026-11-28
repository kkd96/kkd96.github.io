"""Manim CE 0.19.2: manim -qm warehouse_training_scene.py WarehouseTraining

Keep warehouse_model.py and warehouse_scene.py in the same directory. All
traces, action values, averages and policy snapshots come from the same run.
"""

import math

import numpy as np
from manim import (
    Dot, FadeIn, FadeOut, Group, Line, Rectangle, Scene, Transform,
    VGroup, VMobject, ValueTracker, linear,
)

from warehouse_model import (
    ALPHA, GOAL, SEED, START, greedy_route, legal_actions, route_cost,
    shortest_route, train,
)
from warehouse_scene import (
    GRID, INK, MUTED, PAPER, RUST, TEAL, Route, WarehouseGrid, label,
)


NAMES = {"up": "上", "right": "右", "down": "下", "left": "左"}
OBSERVED = "#738D9D"


def heading(title, subtitle):
    return VGroup(label(title, 39, -6.30, 3.23, bold=True),
                  label(subtitle, 22, -6.29, 2.55, MUTED))


def footer(text):
    return VGroup(Line([-6.28, -2.63, 0], [6.28, -2.63, 0], color=GRID),
                  label(text, 22, -6.26, -3.12))


def num(value, digits=2):
    return f"{value:.{digits}f}".replace("-", "−")


def exploratory_example(episodes):
    """Recover a row of Q immediately before a recorded non-greedy move."""
    values = {key: 0.0 for key in episodes[0].q}
    for ep in episodes:
        for index, obs in enumerate(ep.steps, 1):
            if (obs.state == START and obs.explored and obs.action == "right"
                    and obs.target < obs.reward
                    and obs.old_q < max(values[START, a] for a in legal_actions(START))):
                return ep, index, obs, {a: values[START, a] for a in legal_actions(START)}
            values[obs.state, obs.action] = obs.new_q
    raise ValueError("This training history does not contain the illustrated move.")


class WarehouseTraining(Scene):
    def clear_shot(self):
        self.play(FadeOut(Group(*self.mobjects)), run_time=.38)
        self.clear()

    def update_one_cell(self, episodes):
        ep, index, obs, before = exploratory_example(episodes)
        intro = heading("表格型 Q-learning 怎样训练？",
                        "Q 表从 0 开始。每步选动作、观察奖励、更新一项，再继续配送。")
        grid = WarehouseGrid()
        self.add(intro, grid)
        self.wait(1.5)
        title = label("出发点这行 Q 表", 29, .16, 1.45, bold=True)
        columns = list(before)
        positions = dict(zip(columns, (.37, 2.54, 4.68)))
        directions, values = VGroup(), {}
        for a in columns:
            x = positions[a]
            directions.add(label("向" + NAMES[a], 22, x, .81, MUTED))
            values[a] = label(num(before[a]), 26, x, .20, INK, True)
        selected = values[obs.action]
        focus = Rectangle(width=1.71, height=1.26, color=RUST,
                          stroke_width=2.5).move_to([positions[obs.action]+.51, .52, 0])
        sampling = footer(f"第 {ep.number} 回合第 {index} 步，ε = {ep.epsilon:.2f}。这一步随机探索，抽中了向右。")
        self.play(FadeIn(title), FadeIn(directions), *[FadeIn(v) for v in values.values()],
                  FadeIn(sampling), run_time=.6)
        self.wait(1.9)
        clock = ValueTracker(0)
        action = Route(grid, (obs.state, obs.next_state), RUST, clock)
        self.add(action.trail, action.dot)
        self.play(FadeIn(focus), clock.animate.set_value(-obs.reward),
                  run_time=1.25, rate_func=linear)
        action.freeze()
        future = obs.target-obs.reward
        self.play(FadeIn(label(f"即时奖励 {num(obs.reward,0)}     下一格最高 Q 值 {num(future,0)}",
                               23, .17, -.67)), run_time=.5)
        self.wait(1.4)
        target = label(f"更新目标   {num(obs.reward,0)} + ({num(future,0)}) = {num(obs.target,0)}",
                       24, .17, -1.35, RUST, True)
        updated = label(num(obs.new_q), 26, positions[obs.action], .20, RUST, True)
        self.play(FadeIn(target), run_time=.55)
        self.wait(1.5)
        rule = footer(f"学习率 {ALPHA:g}：这一项从 {num(obs.old_q)} 向 {num(obs.target,0)} 移动一半，得到 {num(obs.new_q)}。")
        self.play(Transform(selected, updated), FadeOut(sampling), FadeIn(rule), run_time=.75)
        self.wait(2.8)

    def training_curve(self, episodes):
        n = len(episodes)
        costs = np.array([ep.cost for ep in episodes], dtype=float)
        window = 20
        moving = np.convolve(costs, np.ones(window)/window, mode="valid")
        self.add(heading("240 次配送，实际用时怎样变化？",
                         f"训练中保留随机探索   ·   随机种子 {SEED}   ·   到达终点后返回起点，保留已更新的 Q 表"))
        left, right, bottom, top = -5.27, 5.89, -1.62, 1.22
        floor, ceiling = 6, max(165, 1.04*max(costs))

        def point(ep, cost):
            x = left+(ep-1)/(n-1)*(right-left)
            y = bottom+math.log(cost/floor)/math.log(ceiling/floor)*(top-bottom)
            return np.array([x,y,0])

        axes = VGroup(label("实际配送耗时（对数刻度）", 20, -6.26, 1.68, MUTED))
        for y in (7, 10, 20, 40, 80, 160):
            pos = point(1,y)
            axes.add(Line(pos,point(n,y),color=GRID,stroke_width=1.1),
                     label(str(y),19,left-.60,pos[1],MUTED))
        for e in (1, 40, 80, 120, 160, 200, n):
            x = point(e, floor)[0]
            axes.add(Line([x,bottom,0],[x,bottom-.08,0],color=MUTED),
                     label(str(e),19,x-.17,bottom-.28,MUTED))
        axes.add(label("回合",19,5.57,bottom-.78,MUTED))
        for x, name, color in ((.54,"当回合",OBSERVED),(2.96,"最近 20 回合均值",TEAL)):
            axes.add(Line([x,1.72,0],[x+.38,1.72,0],color=color,stroke_width=4),
                     label(name,20,x+.49,1.72,color))
        self.add(axes)
        clock = ValueTracker(1)
        traces = []
        for first, series, color, width in ((1,costs,OBSERVED,2.8),(window,moving,TEAL,5.0)):
            path = VMobject(stroke_color=color,stroke_width=width)
            path.set_points_as_corners([point(first+i,v) for i,v in enumerate(series)])
            live = path.copy()

            def draw_to_episode(m, path=path, first=first):
                fraction = np.clip((clock.get_value()-first)/(n-first),0,1)
                m.pointwise_become_partial(path,0,float(fraction))
                m.set_stroke(opacity=1 if clock.get_value()>=first else 0)

            live.add_updater(draw_to_episode)
            traces.append(live)
        self.add(*traces)
        tip = footer("灰蓝线记录每次配送的实耗。青线从第 20 回合起，平均最近 20 次实耗。")
        self.add(tip)
        self.play(clock.animate.set_value(window),rate_func=linear,run_time=2.3)
        self.wait(1.4)
        self.play(clock.animate.set_value(n),rate_func=linear,run_time=5.5)
        for trace in traces:
            trace.clear_updaters()
        summary = footer(f"最初 20 回合平均耗时 {moving[0]:.2f}；最后 20 回合平均 {moving[-1]:.2f}，训练中仍会尝试其他路。")
        self.play(FadeOut(tip),FadeIn(summary),run_time=.55)
        self.wait(3.1)

    def evaluate_snapshots(self, episodes):
        n = len(episodes)
        benchmark = shortest_route()
        rollouts = [greedy_route(e.q) for e in episodes]
        matches = [p == benchmark for p in rollouts]
        first_best = matches.index(True)+1
        stable = max((i for i,match in enumerate(matches,1) if not match),default=0)+1
        assert stable<=n
        self.add(heading("把训练暂停，读出此刻的路线",
                         "冻结本回合末的 Q 表，关闭探索，逐格选最大 Q。遇到重复格便结束本次评估。"))
        grid = WarehouseGrid()
        self.add(grid)
        checkpoints = sorted({1,first_best,20,stable})
        for i in checkpoints:
            ep = episodes[i-1]
            route = rollouts[i-1]
            finished = route[-1]==GOAL
            panel = VGroup(label(f"第 {i} 回合末", 31,.16,1.39,bold=True),
                           label("起点各方向的 Q 值",21,.17,.71,MUTED))
            best = max(ep.q[START,a] for a in legal_actions(START))
            chosen = next(a for a in legal_actions(START) if ep.q[START,a]==best)
            for x,a in zip((.20,2.38,4.52),legal_actions(START)):
                color = TEAL if a==chosen else INK
                panel.add(label("向"+NAMES[a],20,x,.08,color),
                          label(num(ep.q[START,a],3),23,x,-.46,color,a==chosen))
            if finished:
                outcome = f"送达：{len(route)-1} 步，耗时 {route_cost(route)}"
            else:
                outcome = "回到已访问格，未送达"
            result = label(outcome,25,.16,-1.42,TEAL if finished else RUST,True)
            if i==1:
                explanation = "向右与向下的 Q 值并列。评估按上、右、下、左的顺序取第一个。"
            elif i==first_best:
                explanation = f"第一次评估走出最优路线。同一回合的训练轨迹含探索，实际耗时 {ep.cost}。"
            elif i==stable:
                explanation = f"第 {i} 至 {n} 回合末的每次评估都走同一条路线，与 Dijkstra 独立核验一致。"
            else:
                explanation = "Q 表仍在更新。此时先向右走进一个拥堵格，同样七步，耗时更长。"
            caption = footer(explanation)
            timer = ValueTracker(0)
            replay = Route(grid,route,TEAL if finished else RUST,timer)
            self.add(replay.trail,replay.dot)
            self.play(FadeIn(panel),FadeIn(caption),run_time=.45)
            self.play(timer.animate.set_value(route_cost(route)),rate_func=linear,run_time=2.6)
            replay.freeze()
            self.play(FadeIn(result),run_time=.3)
            self.wait(2.25 if i!=stable else 3.6)
            if i!=checkpoints[-1]:
                self.play(FadeOut(panel),FadeOut(caption),FadeOut(result),FadeOut(replay.trail),
                          FadeOut(replay.dot),run_time=.30)

    def construct(self):
        self.camera.background_color = PAPER
        episodes = train()
        self.update_one_cell(episodes)
        self.clear_shot()
        self.training_curve(episodes)
        self.clear_shot()
        self.evaluate_snapshots(episodes)
