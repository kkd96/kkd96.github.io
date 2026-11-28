"""Manim CE 0.19.2: manim -qm mv_temperature_scene.py MVTemperature

Keep mv_temperature_model.py in the same directory. Set MANIM_CJK_FONT to
select a Chinese font if none of the common fonts below is installed.
"""

import math
import os

import numpy as np
from manim import (
    Create, DashedLine, Dot, FadeIn, FadeOut, Group, Line, Rectangle, Scene,
    Square, Text, VGroup, VMobject, ValueTracker, linear,
)
from manimpango import list_fonts

from mv_temperature_model import (
    N_STEPS, PATH_SEED, T, TEMPERATURES, X0,
    policy_moments, sample_paths, terminal_moments,
)


PAPER, INK, MUTED, GRID = "#FAF8F2", "#192F3B", "#4B626C", "#D7DEDB"
COLORS = ("#345774", "#007C70", "#B05729")
AVAILABLE_FONTS = set(list_fonts())
FONT = os.getenv("MANIM_CJK_FONT") or next(
    (f for f in ("Noto Sans SC", "Microsoft YaHei", "Noto Sans CJK SC",
                 "PingFang SC", "Source Han Sans SC") if f in AVAILABLE_FONTS),
    "sans-serif",
)


def label(words, size, x, y, color=INK, anchor="left", bold=False):
    text = Text(words, font=FONT, font_size=size, color=color,
                weight="BOLD" if bold else "NORMAL")
    offset = {"left": text.width / 2, "center": 0, "right": -text.width / 2}
    return text.move_to([x + offset[anchor], y, 0])


def title(heading, subheading):
    return VGroup(label(heading, 38, -6.28, 3.22, bold=True),
                  label(subheading, 22, -6.26, 2.50, MUTED))


def footer(sentence):
    return VGroup(Line([-6.28, -2.78, 0], [6.28, -2.78, 0],
                       color=GRID, stroke_width=1.5),
                  label(sentence, 23, -6.24, -3.23))


def diamond(x, y):
    return (Square(side_length=.17, stroke_width=0,
                   fill_color=COLORS[0], fill_opacity=1)
            .rotate(math.pi / 4).move_to([x, y, 0]))


def curve(points, color, width=4):
    return VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(points)


class Chart:
    """A fixed screen rectangle with separate data coordinates for each shot."""

    left, right, bottom, top = -5.48, 5.78, -1.45, 1.16

    def __init__(self, xlim, ylim):
        self.xlim, self.ylim = xlim, ylim

    def point(self, x, y):
        px = self.left + (x-self.xlim[0]) / (self.xlim[1]-self.xlim[0]) * (self.right-self.left)
        py = self.bottom + (y-self.ylim[0]) / (self.ylim[1]-self.ylim[0]) * (self.top-self.bottom)
        return np.array([px, py, 0.0])

    def axes(self, xticks, yticks, xlabel, ylabel, yformat):
        axes = VGroup(label(ylabel, 20, self.left, self.top+.32, MUTED))
        for y in yticks:
            pos = self.point(self.xlim[0], y)
            axes.add(Line(pos, self.point(self.xlim[1], y), color=GRID, stroke_width=1.2),
                     label(yformat(y), 20, self.left-.18, pos[1], MUTED, "right"))
        axes.add(Line([self.left, self.bottom, 0], [self.right, self.bottom, 0],
                      color=MUTED, stroke_width=1.6))
        for x in xticks:
            px = self.point(x, self.ylim[0])[0]
            axes.add(Line([px, self.bottom, 0], [px, self.bottom-.07, 0], color=MUTED),
                     label(f"{x:g}", 20, px, self.bottom-.27, MUTED, "center"))
        axes.add(label(xlabel, 20, self.right, self.bottom-.77, MUTED, "right"))
        return axes


def legend(positions=False):
    items = VGroup()
    for i, (temperature, x) in enumerate(zip(TEMPERATURES, (-5.50, -1.55, 2.42))):
        if i == 0 and positions:
            items.add(diamond(x+.18, 1.97))
        else:
            items.add(Line([x, 1.97, 0], [x+.41, 1.97, 0],
                           color=COLORS[i], stroke_width=5))
        items.add(label(f"λ = {temperature:g}", 22, x+.55, 1.97, COLORS[i], bold=True))
    return items


class MVTemperature(Scene):
    """Compare conditional policies, a coupled realization, and exact risk."""

    def position_laws(self):
        moments = [policy_moments(0, X0, temperature) for temperature in TEMPERATURES]
        mean = moments[0][0]
        sd_low, sd_high = [math.sqrt(variance) for _, variance in moments[1:]]
        chart = Chart((-2, 3), (0, 1.03))
        axes = chart.axes(range(-2, 4), (0, .25, .5, .75, 1),
                          "股票仓位（贴现金额）", "概率密度（正温度）", lambda y: f"{y:g}")
        header = title("探索温度如何改变仓位？",
                       f"Wang 与 Zhou（2020 MF）  ·  固定期初状态，贴现财富 = {X0:g}")
        self.add(header, axes, legend(positions=True))
        middle = chart.point(mean, 0)[0]
        guide = DashedLine([middle, -2.17, 0], [middle, chart.top, 0],
                           dash_length=.08, color="#88999D", stroke_width=1.5)
        mass = VGroup(diamond(middle, -2.17),
                      label(f"概率 1 在 {mean:.3f}", 19, middle+.21, -2.17, COLORS[0]))
        intro = footer("零温时只选一个仓位。菱形标记它的位置。")
        self.play(FadeIn(guide), FadeIn(mass), FadeIn(intro), run_time=.8)
        self.wait(2.1)

        us = np.linspace(*chart.xlim, 181)
        for sd, color in [(sd_low, COLORS[1]), (sd_high, COLORS[2])]:
            density = np.exp(-.5*((us-mean)/sd)**2)/(sd*math.sqrt(2*math.pi))
            self.play(Create(curve([chart.point(u,p) for u,p in zip(us,density)], color)),
                      run_time=1.7, rate_func=linear)
            self.wait(.5)
        conclusion = footer(f"均值同为 {mean:.3f}。两档正温的标准差分别为 {sd_low:.3f} 和 {sd_high:.3f}。")
        self.play(FadeOut(intro), FadeIn(conclusion), run_time=.5)
        self.wait(4)

    def wealth_paths(self):
        times, paths = sample_paths()
        # A little headroom around this realization; tick intervals are 0.05.
        step = .05
        lo = step*math.floor((paths.min()-.005)/step)
        hi = step*math.ceil((paths.max()+.005)/step)
        chart = Chart((0, T), (lo, hi))
        axes = chart.axes(np.linspace(0,T,5), np.arange(lo, hi+step/2, step),
                          "时间（年）", "贴现财富", lambda y: f"{y:.2f}")
        header = title("同一组噪声下，三条财富轨迹怎样分开？",
                       f"一组松弛财富路径  ·  Euler 网格 {N_STEPS} 步  ·  随机种子 {PATH_SEED}")
        note = footer("三种温度共用松弛方程的布朗增量，各自按当前财富计算仓位。")
        self.add(header, axes, legend(), note)
        self.wait(1.7)
        clock = ValueTracker(0)
        trails = VGroup()
        dots = VGroup()
        for path, color in zip(paths, COLORS):
            full = curve([chart.point(t,x) for t,x in zip(times,path)], color, 3.5)
            trace = full.copy()
            trace.add_updater(lambda m, g=full: m.pointwise_become_partial(g, 0, clock.get_value()/T))
            tip = Dot(radius=.061, color=color, stroke_color=PAPER, stroke_width=.6)
            tip.add_updater(lambda m, values=path: m.move_to(
                chart.point(clock.get_value(), np.interp(clock.get_value(), times, values))))
            trails.add(trace)
            dots.add(tip)
        self.add(trails, dots)
        self.play(clock.animate.set_value(T), run_time=7.8, rate_func=linear)
        for item in (*trails, *dots):
            item.clear_updaters()
        endpoints = VGroup(label("本条路径终值", 22, -6.24, -3.21, bold=True),
                           *[label(f"λ={lam:g}   {path[-1]:.3f}", 21, x, -3.21, color)
                             for lam,path,x,color in zip(TEMPERATURES,paths,(-3.52,-.28,3.05),COLORS)])
        self.play(FadeOut(note[1]), FadeIn(endpoints), run_time=.6)
        self.wait(4)

    def terminal_risk(self):
        moments = [terminal_moments(temperature) for temperature in TEMPERATURES]
        common_mean, base_variance = moments[0]
        header = title("换成所有路径的平均，会看到什么？",
                       f"连续时间模型的解析结果  ·  期限 {T:g} 年  ·  三种温度的终端均值均为 {common_mean:.2f}")
        left, scale = -3.73, 8.75/.033
        axis_y = -1.72
        axes = VGroup(label("终端财富方差（贴现金额的平方）", 22, left, 1.71, MUTED))
        for tick in (0, .01, .02, .03):
            x = left + tick*scale
            axes.add(Line([x, axis_y, 0], [x, 1.21, 0], color=GRID, stroke_width=1.3),
                     label(f"{tick:.2f}", 21, x, axis_y-.30, MUTED, "center"))
        self.add(header, axes)
        self.wait(.8)
        for (temperature,color), (_,variance), y in zip(zip(TEMPERATURES,COLORS),
                                                       moments,(.91,-.06,-1.03)):
            baseline_w = base_variance*scale
            row = VGroup(label(f"λ = {temperature:g}", 26, -6.18, y, color, bold=True))
            row.add(Rectangle(width=baseline_w,height=.40,stroke_width=0,
                              fill_color=COLORS[0],fill_opacity=1)
                    .move_to([left+baseline_w/2, y, 0]))
            extra_w = (variance-base_variance)*scale
            if extra_w > 0:
                row.add(Rectangle(width=extra_w,height=.40,stroke_width=0,
                                  fill_color=color,fill_opacity=1)
                        .move_to([left+baseline_w+extra_w/2, y, 0]))
            row.add(label(f"{variance:.5f}", 23, left+variance*scale+.14, y,
                          color, bold=True))
            self.play(FadeIn(row),run_time=.66)
            self.wait(.39)
        note = footer("蓝色为经典策略的方差。探索额外增加的方差恰为 λT/2。")
        self.play(FadeIn(note),run_time=.55)
        self.wait(4.8)

    def construct(self):
        self.camera.background_color = PAPER
        self.position_laws()
        self.play(FadeOut(Group(*self.mobjects)),run_time=.45)
        self.clear()
        self.wealth_paths()
        self.play(FadeOut(Group(*self.mobjects)),run_time=.45)
        self.clear()
        self.terminal_risk()
