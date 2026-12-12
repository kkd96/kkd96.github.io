(() => {
  const figure = document.getElementById("smp-slope");
  const input = figure.querySelector("input");
  const [frequency, maxError, magnification] = figure.querySelectorAll("output");
  const [overview, closeup] = figure.querySelectorAll("canvas");

  function plot(canvas, n, zoom) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);

    const style = getComputedStyle(figure);
    const color = name => style.getPropertyValue("--slope-" + name).trim();
    const left = 51;
    const right = width - 22;
    const top = 26;
    const bottom = height - 41;
    const x = a => (left + right) / 2 + a * zoom * (right - left) / 2;
    const y = value => (top + bottom) / 2 - value * zoom * (bottom - top) / 1.2;
    const label = value => Number(value.toPrecision(3)).toString().replace("-", "−");

    function line(x1, y1, x2, y2) {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    if (zoom === 1) {
      ctx.fillStyle = color("highlight");
      ctx.fillRect(x(-1 / n), top, x(1 / n) - x(-1 / n), bottom - top);
    }
    ctx.font = '12px system-ui, "Microsoft YaHei", sans-serif';
    ctx.fillStyle = color("muted");
    ctx.textAlign = "left";
    ctx.fillText("优势率", left, top - 11);
    ctx.textAlign = "center";
    ctx.fillText("动作 a", x(0), height - 3);
    for (const tick of [-1, 0, 1]) {
      const action = tick / zoom;
      const value = 0.6 * tick / zoom;
      ctx.strokeStyle = color(tick === 0 ? "muted" : "grid");
      ctx.lineWidth = tick === 0 ? 0.9 : 0.7;
      line(x(action), top, x(action), bottom);
      line(left, y(value), right, y(value));
      ctx.textAlign = "center";
      ctx.fillText(label(action), x(action), bottom + 17);
      ctx.textAlign = "right";
      ctx.fillText(label(value), left - 6, y(value) + 4);
    }

    function curve(evaluate, ink, dash) {
      ctx.beginPath();
      ctx.strokeStyle = color(ink);
      ctx.lineWidth = 2.4;
      ctx.setLineDash(dash);
      const samples = Math.ceil(4 * (right - left));
      for (let i = 0; i <= samples; i++) {
        const action = (2 * i / samples - 1) / zoom;
        ctx.lineTo(x(action), y(evaluate(action)));
      }
      ctx.stroke();
    }

    const trueRate = a => -0.4 * a;
    curve(trueRate, "true", []);
    curve(a => trueRate(a) + Math.sin(n * a) / n, "fit", [5, 3]);
    ctx.fillStyle = style.color;
    ctx.beginPath();
    ctx.arc(x(0), y(0), 3, 0, 2 * Math.PI);
    ctx.fill();
  }

  function redraw() {
    const n = Number(input.value);
    frequency.value = magnification.value = n;
    maxError.value = (1 / n).toFixed(4);
    plot(overview, n, 1);
    plot(closeup, n, n);
  }

  input.addEventListener("input", redraw);
  figure.hidden = false;
  new ResizeObserver(redraw).observe(figure);
  new MutationObserver(redraw).observe(document.documentElement, {
    attributes: true, attributeFilter: ["data-theme"]
  });
  redraw();
})();
