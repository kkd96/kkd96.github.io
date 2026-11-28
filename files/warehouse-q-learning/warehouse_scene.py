"""Render with Manim Community 0.19.2: manim -qm warehouse_scene.py WarehouseQLearning

Keep warehouse_model.py alongside this file. Set MANIM_CJK_FONT to override
the automatically selected Chinese typeface. The video is silent by design.
"""

import os
from bisect import bisect_right

import numpy as np
from manimpango import list_fonts
from manim import (
    Dot, FadeIn, FadeOut, Line, Rectangle, RoundedRectangle,
    Scene, Text, VGroup, VMobject, ValueTracker, linear,
)

from warehouse_model import ALPHA, EPISODES, GOAL, MAP, SEED, START
from warehouse_model import entry_cost, greedy_route, route_cost, train


PAPER, INK, MUTED = "#FAF8F2", "#192F3B", "#48616A"
TEAL, RUST, AMBER = "#00766D", "#A94A23", "#F4C79B"
WALL, GRID = "#364D57", "#CDD6CF"
FONT = os.getenv("MANIM_CJK_FONT") or next(
    (name for name in ("Noto Sans SC", "Microsoft YaHei", "Noto Sans CJK SC",
                       "PingFang SC", "Source Han Sans SC") if name in list_fonts()),
    "sans-serif",
)


def label(value, size, x, y, color=INK, bold=False):
    """Left-align a string at x; center it vertically at y."""
    text = Text(str(value), font=FONT, font_size=size, color=color,
                weight="BOLD" if bold else "NORMAL")
    return text.move_to([x + text.width / 2, y, 0])


class WarehouseGrid(VGroup):
    side = 0.90

    def center_of(self, cell):
        row, col = cell
        return np.array([-5.91 + col * self.side, 1.46 - row * self.side, 0])

    def __init__(self):
        super().__init__()
        for row, line in enumerate(MAP):
            for col, tile in enumerate(line):
                pos = self.center_of((row, col))
                fill = {"#": WALL, "~": AMBER, "S": "#CEE8DF",
                        "G": "#CEE8DF"}.get(tile, "#FFFFFF")
                cell = RoundedRectangle(width=self.side-.035, height=self.side-.035,
                                        corner_radius=.065, stroke_width=1.2,
                                        stroke_color=GRID, fill_color=fill, fill_opacity=1)
                self.add(cell.move_to(pos))
                if tile == "#":
                    for y in (-.10, .10):
                        self.add(Line(pos+[-.23, y, 0], pos+[.23, y, 0],
                                      stroke_width=2, color="#758A90"))
                elif tile in ("S", "G"):
                    tag = "起" if tile == "S" else "终"
                    self.add(label(tag, 15, pos[0]-.34, pos[1]+.25, TEAL, True))

        for x, color, name in [(-6.31, "#FFFFFF", "普通格  1"),
                               (-4.29, AMBER, "拥堵格  4"), (-2.23, WALL, "货架")]:
            key = Rectangle(width=.22, height=.22, stroke_color=GRID,
                            stroke_width=1.2, fill_color=color, fill_opacity=1)
            self.add(key.move_to([x+.11, -2.02, 0]), label(name, 19, x+.32, -2.02))


class Route:
    """Draw a moving robot and its trail on the simulated travel-time clock."""
    def __init__(self, grid, cells, color, clock, offset=0):
        positions = [grid.center_of(cell) + [0, offset, 0] for cell in cells]
        times = [0]
        for cell in cells[1:]:
            times.append(times[-1]+entry_cost(cell))
        template = VMobject(stroke_color=color, stroke_width=6)
        template.set_points_as_corners(positions)
        self.trail = template.copy().set_z_index(3)
        self.trail.pointwise_become_partial(template, 0, 0)
        self.dot = Dot(point=positions[0], radius=.115, color=color,
                       stroke_color=PAPER, stroke_width=2).set_z_index(5)

        def fraction():
            t = min(clock.get_value(), times[-1])
            if t >= times[-1]:
                return 1.0
            idx = bisect_right(times, t)-1
            step = (t-times[idx])/(times[idx+1]-times[idx])
            return (idx+step)/(len(cells)-1)

        self.trail.add_updater(lambda m: m.pointwise_become_partial(template, 0, fraction()))
        self.dot.add_updater(lambda m: m.move_to(template.point_from_proportion(fraction())))

    def freeze(self):
        self.trail.clear_updaters()
        self.dot.clear_updaters()


class WarehouseQLearning(Scene):
    """One observed update, two frozen policies, and a shared-clock comparison."""
    def header(self, title, subtitle):
        return VGroup(label(title, 40, -6.32, 3.20, bold=True),
                      label(subtitle, 23, -6.31, 2.55, MUTED))

    def foot(self, text):
        return VGroup(Line([-6.30,-2.65,0], [6.28,-2.65,0], color=GRID, stroke_width=1.4),
                      label(text, 23, -6.30, -3.12))

    def travel(self, clock, value, seconds):
        self.play(clock.animate.set_value(value), run_time=seconds, rate_func=linear)

    def construct(self):
        self.camera.background_color = PAPER
        episodes = train(seed=SEED, episodes=EPISODES)
        # Select the actual first rightward departure from S in this run.
        example, index, step = next(
            (ep, idx, obs) for ep in episodes for idx, obs in enumerate(ep.steps, 1)
            if obs.state == START and obs.action == "right"
        )
        grid = WarehouseGrid()
        header = self.header("一次拥堵，怎样改变 Q 值？",
                             f"训练采样   ·   第 {example.number} 回合，第 {index} 步   ·   随机种子 {SEED}")
        foot = self.foot("机器人要从起点送到终点，目标是尽量缩短总耗时。")
        action = VGroup(label("从起点向右走一格", 31, .12, 1.36, bold=True),
                        label("进入橙色格，耗时 4 个单位。", 23, .12, .72, MUTED))
        self.play(FadeIn(header), FadeIn(grid), FadeIn(foot), run_time=.8)
        self.wait(1.55)
        timer = ValueTracker(0)
        sample = Route(grid, [step.state,step.next_state], RUST, timer)
        self.add(sample.trail,sample.dot)
        self.play(FadeIn(action), run_time=.45)
        self.travel(timer, entry_cost(step.next_state), 1.5)
        sample.freeze()
        future = step.target-step.reward
        details = VGroup(
            label(f"奖励 {step.reward:g}  +  下一格最高 Q 值 {future:g}", 22, .12, -.05),
            label(f"更新目标  {step.target:g}", 26, .12, -.65, RUST, True),
            label(f"旧值 {step.old_q:g}  →  新值 {step.new_q:g}", 32, .12, -1.47, TEAL, True),
        )
        foot2 = self.foot(f"学习率为 {ALPHA:g}，Q 值向本次目标移动一半。")
        self.play(FadeIn(details[0]),FadeIn(details[1]),FadeOut(foot),FadeIn(foot2),run_time=.7)
        self.wait(1.8)
        self.play(FadeIn(details[2]),run_time=.5)
        self.wait(2.4)

        second = self.header("训练之后，机器人会选哪条路？",
                             "策略评估   ·   冻结当前 Q 表，每一步都选 Q 值最高的动作")
        self.play(FadeOut(header),FadeOut(foot2),FadeOut(action),FadeOut(details),
                  FadeOut(sample.trail),FadeOut(sample.dot),FadeIn(second),run_time=.65)
        for number in (20, EPISODES):
            episode = episodes[number-1]
            path = greedy_route(episode.q)
            assert path[-1] == GOAL
            cost = route_cost(path)
            slow_visits = sum(entry_cost(cell)>1 for cell in path[1:])
            panel = VGroup(
                label(f"训练至第 {number} 回合", 30, .12, 1.36, bold=True),
                label(f"{len(path)-1} 步", 39, .12, .35, TEAL, True),
                label(f"进入拥堵格 {slow_visits} 次", 23, .12, -.39, MUTED),
                label(f"总耗时  {cost}", 32, .12, -1.35, bold=True),
            )
            caption = self.foot("两次评估使用同一仓库、同一起点和终点。")
            clock = ValueTracker(0)
            replay = Route(grid,path,TEAL,clock)
            self.add(replay.trail,replay.dot)
            self.play(FadeIn(panel[:3]),FadeIn(caption),run_time=.55)
            self.travel(clock,cost,3.5)
            replay.freeze()
            self.play(FadeIn(panel[3]),run_time=.4)
            self.wait(1.65)
            self.play(FadeOut(panel),FadeOut(replay.trail),FadeOut(replay.dot),
                      FadeOut(caption),run_time=.4)

        final = self.header("多走两步，反而先到",
                            f"同步计时   ·   第 {EPISODES} 回合的贪心策略与直行方案同时出发")
        self.play(FadeOut(second),FadeIn(final),run_time=.6)
        best = greedy_route(episodes[-1].q)
        direct = tuple((START[0],c) for c in range(START[1],GOAL[1]+1))
        fast,slow = route_cost(best),route_cost(direct)
        panel = VGroup(
            label(f"学得的绕行路线  /  {len(best)-1} 步", 26, .12, 1.33, TEAL, True),
            label(f"横向直行路线  /  {len(direct)-1} 步", 26, .12, -.14, RUST, True),
        )
        initial = self.foot("两条路线使用同一只钟。拥堵格的通行时间是普通格的 4 倍。")
        self.play(FadeIn(panel),FadeIn(initial),run_time=.5)
        clock = ValueTracker(0)
        detour = Route(grid,best,TEAL,clock,.075)
        straight = Route(grid,direct,RUST,clock,-.075)
        self.add(detour.trail,straight.trail,detour.dot,straight.dot)
        self.wait(.9)
        self.travel(clock,fast,3.5)
        reached = label(f"耗时 {fast}　已送达", 28, .12, .65, TEAL)
        self.play(FadeIn(reached),run_time=.4)
        self.wait(.8)
        self.travel(clock,slow,(slow-fast)*.5)
        detour.freeze()
        straight.freeze()
        later = label(f"耗时 {slow}　已送达", 28, .12, -.84, RUST)
        last = self.foot(f"直行要经过两个拥堵格。绕开它们，这一趟节省了 {slow-fast} 个时间单位。")
        self.play(FadeIn(later),FadeOut(initial),FadeIn(last),run_time=.65)
        self.wait(3)
