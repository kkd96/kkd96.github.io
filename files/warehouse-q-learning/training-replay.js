(() => {
  const root = document.getElementById("warehouse-training-replay");
  if (!root) return;

  const get = (name) => root.querySelector("[data-" + name + "]");
  const slider = get("round");
  const jumps = [...root.querySelectorAll("button[data-jump]")];
  const directions = [
    {key: "up", name: "上", arrow: "↑", dr: -1, dc: 0},
    {key: "right", name: "右", arrow: "→", dr: 0, dc: 1},
    {key: "down", name: "下", arrow: "↓", dr: 1, dc: 0},
    {key: "left", name: "左", arrow: "←", dr: 0, dc: -1}
  ];

  async function start() {
    const response = await fetch(root.dataset.history);
    if (!response.ok) throw new Error("Training history unavailable");
    const {map, episodes, startActions} = await response.json();
    const grid = get("grid");
    grid.style.gridTemplateColumns = "repeat(" + map[0].length + ", minmax(0, 1fr))";
    const cells = map.map(row => [...row].map(tile => {
      const cell = document.createElement("div");
      cell.className = "warehouse-replay__cell";
      cell.classList.toggle("is-wall", tile === "#");
      cell.classList.toggle("is-slow", tile === "~");
      if (tile === "S" || tile === "G") {
        const tag = document.createElement("small");
        tag.textContent = tile === "S" ? "起" : "终";
        cell.append(tag);
      }
      const mark = document.createElement("span");
      cell.append(mark);
      grid.append(cell);
      return {cell, mark};
    }));
    const qValues = startActions.map(action => {
      const group = document.createElement("div");
      const term = document.createElement("dt");
      term.textContent = directions.find(d => d.key === action).name;
      const value = document.createElement("dd");
      group.append(term, value);
      get("q").append(group);
      return value;
    });

    function draw(number) {
      slider.value = number;
      const ep = episodes[number - 1];
      const route = ep.route;
      const reached = ep.evaluationCost !== null;
      const moves = [];
      for (const row of cells) {
        for (const {cell, mark} of row) {
          cell.classList.remove("is-visited", "is-repeat");
          mark.textContent = "";
        }
      }
      for (let i = 0; i < route.length; i++) {
        const [r, c] = route[i];
        const {cell, mark} = cells[r][c];
        cell.classList.add("is-visited");
        if (i === route.length - 1) {
          if (reached) mark.textContent = "✓";
          else cell.classList.add("is-repeat");
        } else {
          const [nr, nc] = route[i + 1];
          const dir = directions.find(d => d.dr === nr - r && d.dc === nc - c);
          mark.textContent = dir.arrow;
          moves.push(dir.name);
        }
      }
      const result = reached ? "送达，耗时 " + ep.evaluationCost : "进入循环，未送达";
      grid.setAttribute("aria-label", "冻结策略从起点依次向" + moves.join("、") + "。" + result);
      get("selected").textContent = number + " / " + episodes.length;
      get("training-cost").textContent = ep.trainingCost;
      get("epsilon").textContent = (ep.epsilon * 100).toLocaleString("zh-CN", {maximumFractionDigits: 1}) + "%";
      get("evaluation").textContent = result;
      ep.startQ.forEach((value, i) => { qValues[i].textContent = value.toFixed(2); });
      for (const btn of jumps) btn.setAttribute("aria-pressed", Number(btn.dataset.jump) === number);
      get("status").textContent = "第 " + number + " 回合，训练耗时 " + ep.trainingCost + "。冻结策略" + result + "。";
    }
    slider.max = episodes.length;
    slider.addEventListener("input", () => draw(Number(slider.value)));
    slider.disabled = false;
    for (const btn of jumps) {
      btn.disabled = Number(btn.dataset.jump) > episodes.length;
      btn.addEventListener("click", () => draw(Number(btn.dataset.jump)));
    }
    get("panels").hidden = false;
    draw(1);
  }
  start().catch(() => {
    const status = get("status");
    status.classList.remove("warehouse-replay__sr");
    status.textContent = "训练记录暂未载入。可刷新本页，或参照下方正文与动画。";
  });
})();
