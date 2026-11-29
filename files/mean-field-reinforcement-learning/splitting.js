(function () {
  const figure = document.getElementById("mean-field-splitting");
  if (!figure) return;

  const move = figure.querySelector('input[type="range"]');
  const outcome = figure.querySelector("select");
  const summary = figure.querySelector(".mf-splitting__summary");
  const descriptions = ["向左走到 5 号格", "留在 6 号格", "向右走到 7 号格"];

  function update() {
    const percent = Number(move.value);
    const probabilities = [percent / 2, 100 - percent, percent / 2];
    move.setAttribute("aria-valuetext", percent + "%");
    figure.querySelector("[data-mf-probability]").textContent = percent + "%";
    Array.from(outcome.options).forEach(function (option, index) {
      option.disabled = probabilities[index] === 0;
    });
    if (probabilities[Number(outcome.value)] === 0) {
      outcome.value = String(probabilities.findIndex(value => value > 0));
    }

    const selected = Number(outcome.value);
    figure.querySelectorAll("[data-mf-law]").forEach(function (row) {
      const values = row.dataset.mfLaw === "conditional"
        ? probabilities.map((value, index) => index === selected ? 100 : 0)
        : probabilities;
      row.querySelectorAll("td").forEach(function (cell, index) {
        cell.querySelector("span").textContent = values[index] + "%";
        cell.querySelector("progress").value = values[index];
      });
    });
    summary.textContent = "移动概率为 " + percent + "% 时，全体" + descriptions[selected]
      + "的机会是 " + probabilities[selected] + "%。一旦抽中这个结果，这一轮就有 100% 的人在 "
      + (selected + 5) + " 号格。";
  }

  move.addEventListener("input", update);
  outcome.addEventListener("change", update);
  update();
  figure.querySelector(".mf-splitting__controls").hidden = false;
})();
