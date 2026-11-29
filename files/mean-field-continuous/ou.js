(function () {
  "use strict";
  const figure = document.getElementById("mean-field-continuous");
  if (!figure) return;

  const canvas = figure.querySelector("canvas");
  const context = canvas.getContext("2d");
  if (!context) return;
  const kInput = figure.querySelector("#mf-ou-k");
  const sigmaInput = figure.querySelector("#mf-ou-sigma");
  const summary = figure.querySelector("#mf-ou-summary");
  const horizon = 4, steps = 80, delta = horizon / steps;
  const ell = 0.5, sigma = 0.6, normalQuantile = 1.959963984540054;

  // These are the standardized innovations of the exact OU grid transition.
  let seed = 2026;
  function uniform() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  }
  const shocks = Array.from({ length: steps }, function () {
    return Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
  });

  function trajectory(k, sigma0) {
    const decay = Math.exp(-ell * delta);
    const amplitude = sigma0 * Math.sqrt(-Math.expm1(-2 * ell * delta) / (2 * ell));
    let mean = 1;
    return Array.from({ length: steps + 1 }, function (_, n) {
      if (n > 0) mean = decay * mean + amplitude * shocks[n - 1];
      const t = n * delta;
      // Given the common noise, X-m follows an OU process driven only by W.
      const variance = 0.25 * Math.exp(-2 * k * t)
        + sigma * sigma * -Math.expm1(-2 * k * t) / (2 * k);
      const sd = Math.sqrt(variance);
      return { t, mean, average: Math.exp(-ell * t), sd,
        lower: mean - normalQuantile * sd, upper: mean + normalQuantile * sd };
    });
  }

  function draw(points) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
    const style = getComputedStyle(figure);
    const color = token => style.getPropertyValue("--ou-" + token).trim();
    const left = 31, right = width - 13, top = 26, bottom = height - 33;
    // Use one vertical scale across every allowed parameter setting.
    const x = t => left + t / horizon * (right - left);
    const y = v => bottom - (v + 2.5) / 6 * (bottom - top);

    context.fillStyle = color("surface");
    context.fillRect(0, 0, width, height);
    context.font = '12px "Microsoft YaHei", sans-serif';
    context.fillStyle = color("muted");
    context.textAlign = "left";
    context.fillText("状态", left, 17);
    context.textAlign = "right";
    for (let tick = -2; tick <= 3; tick++) {
      context.strokeStyle = color("grid");
      context.lineWidth = tick === 0 ? 1.5 : 1;
      context.beginPath();
      context.moveTo(left, y(tick));
      context.lineTo(right, y(tick));
      context.stroke();
      context.fillText(String(tick), left - 7, y(tick) + 4);
    }
    context.textAlign = "center";
    for (let t = 0; t <= horizon; t++) context.fillText(String(t), x(t), bottom + 14);
    context.fillText("时间 t", (left + right) / 2, height - 2);

    context.fillStyle = color("band");
    context.beginPath();
    context.moveTo(x(0), y(points[0].upper));
    points.forEach(p => context.lineTo(x(p.t), y(p.upper)));
    for (let i = points.length - 1; i >= 0; i--) context.lineTo(x(points[i].t), y(points[i].lower));
    context.closePath();
    context.fill();

    function curve(field, stroke, weight, dash) {
      context.beginPath();
      context.moveTo(x(0), y(points[0][field]));
      points.forEach(p => context.lineTo(x(p.t), y(p[field])));
      context.strokeStyle = stroke;
      context.lineWidth = weight;
      context.lineJoin = "round";
      context.setLineDash(dash);
      context.stroke();
    }
    curve("mean", color("mean"), 2.8, []);
    curve("average", color("average"), 1.7, [6, 4]);
    context.setLineDash([]);
  }

  let points;
  function update() {
    const k = Number(kInput.value), sigma0 = Number(sigmaInput.value);
    kInput.previousElementSibling.querySelector("output").textContent = k.toFixed(1);
    sigmaInput.previousElementSibling.querySelector("output").textContent = sigma0.toFixed(1);
    points = trajectory(k, sigma0);
    draw(points);
    const end = points[steps];
    const format = value => value.toFixed(2).replace("-", "−");
    summary.textContent = "在 t = 4，条件均值为 " + format(end.mean)
      + "，条件标准差为 " + format(end.sd)
      + "，人群中间 95% 的状态范围为 [" + format(end.lower) + ", " + format(end.upper) + "]。";
  }

  canvas.hidden = false;
  figure.querySelector("img").hidden = true;
  figure.querySelector(".mf-ou__controls").hidden = false;
  update();
  kInput.addEventListener("input", update);
  sigmaInput.addEventListener("input", update);
  if (window.ResizeObserver) new ResizeObserver(() => draw(points)).observe(figure.querySelector(".mf-ou__plot"));
  else window.addEventListener("resize", () => draw(points));
  new MutationObserver(() => draw(points)).observe(document.documentElement, {
    attributes: true, attributeFilter: ["data-theme"]
  });
})();
