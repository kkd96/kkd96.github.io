(function () {
  const figure = document.getElementById("mean-field-eleven");
  if (!figure) return;

  const target = Array.from(figure.querySelectorAll('[data-distribution="target"] b'), label => Number(label.textContent));
  const currentCells = figure.querySelectorAll('[data-distribution="current"] li');
  const steps = figure.querySelector(".mf-eleven__steps");
  const status = figure.querySelector(".mf-eleven__status span");
  const descriptions = [
    "起点处，100% 的人都站在 6 号格。目标只需要 30% 留在这里。",
    "各有 35% 走到 5、7 号格，30% 留在中心。有些人还要继续往外走。",
    "各有 15% 到达 4、8 号格。其中每侧还各有全体的 5% 要再走一格。",
    "最远的两组到达 3、9 号格。逐格对照，两排的占比已经完全相同。"
  ];

  function showStep(event) {
    const step = Number(event.target.value);
    const masses = Array(target.length).fill(0);
    const start = 5; // Zero-based index of cell 6.
    target.forEach((mass, destination) => {
      const offset = destination - start;
      const travelled = Math.sign(offset) * Math.min(step, Math.abs(offset));
      masses[start + travelled] += mass;
    });
    currentCells.forEach((cell, index) => {
      cell.style.setProperty("--mass", masses[index] + "%");
      cell.querySelector("b").textContent = masses[index];
      cell.setAttribute("aria-label", (index + 1) + " 号格，" + masses[index] + "%");
    });
    status.textContent = descriptions[step];
  }

  steps.addEventListener("change", showStep);
  steps.hidden = false;
})();
