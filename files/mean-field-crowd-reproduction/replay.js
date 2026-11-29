(async function () {
  "use strict";
  const figure = document.getElementById("mean-field-crowd-replay");
  if (!figure) return;
  const policies = ["mfg", "mfc"];
  const maps = policies.map(key => figure.querySelector(".mf-replay__" + key + " canvas"));
  const contexts = maps.map(canvas => canvas.getContext("2d"));
  if (contexts.some(ctx => !ctx)) return;

  // The native movie remains usable when the data file cannot be reached.
  let data;
  try {
    const response = await fetch(figure.dataset.source);
    if (!response.ok) return;
    data = await response.json();
    if (data.times.length < 2 || policies.some(key =>
      ["positions", "distance", "crowd", "control"].some(metric =>
        data[key][metric].length !== data.times.length))) return;
  } catch {
    return;
  }

  const rows = [...figure.querySelectorAll("tr[data-metric]")];
  const time = figure.querySelector("[data-time]");
  const slider = figure.querySelector("input[type=range]");
  const play = figure.querySelector("[data-play]");
  const last = data.times.length - 1;
  const boundMin = data.start.map((value,d) => Math.min(value, data.target[d]));
  const boundMax = data.start.map((value,d) => Math.max(value, data.target[d]));
  const centers = {}, proximity = {};
  for (const key of policies) {
    centers[key] = [];
    proximity[key] = [];
    for (const points of data[key].positions) {
      const total = [0,0];
      let pairSum = points.length; // All diagonal self-pairs contribute one.
      points.forEach((point,i) => {
        for (let d = 0; d < 2; d++) {
          total[d] += point[d];
          boundMin[d] = Math.min(boundMin[d], point[d]);
          boundMax[d] = Math.max(boundMax[d], point[d]);
        }
        for (let j = 0; j < i; j++) {
          const dx = point[0] - points[j][0], dy = point[1] - points[j][1];
          pairSum += 2 * Math.exp(-(dx*dx+dy*dy)/(2*0.8*0.8));
        }
      });
      centers[key].push(total.map(value => value/points.length));
      proximity[key].push(pairSum/(points.length*points.length));
    }
  }
  slider.max = last;
  let frame = last, animation = 0;
  const palette = {};
  const heatMaps = {};
  function updatePalette() {
    const style = getComputedStyle(figure);
    for (const name of ["ink","muted","grid","mfg","mfc","bg","density"]) {
      palette[name] = style.getPropertyValue("--replay-" + name).trim();
    }
  }
  updatePalette();
  // Sample the empirical Gaussian kernel on a common spatial grid. The
  // separable kernel avoids doing an exponential for every particle/pixel pair.
  const kernelWidth = 0.8, margin = 3*kernelWidth;
  const west = boundMin[0]-margin, north = boundMax[1]+margin;
  const heatWidth = boundMax[0]+margin-west, heatHeight = north-boundMin[1]+margin;
  const cols = 72, gridRows = Math.max(20,Math.min(110,Math.round(cols*heatHeight/heatWidth)));
  function heatMap(key, points) {
    const cached = heatMaps[key];
    if (cached && cached.frame === frame && cached.color === palette.density) return cached.canvas;
    const canvas = cached ? cached.canvas : document.createElement("canvas");
    canvas.width = cols; canvas.height = gridRows;
    const context = canvas.getContext("2d");
    const samples = new Float32Array(cols*gridRows), xKernel = new Float32Array(cols);
    const denom = 2*kernelWidth*kernelWidth;
    for (const [px,py] of points) {
      for (let c=0; c<cols; c++) {
        const dx = west+(c+.5)*heatWidth/cols-px;
        xKernel[c] = Math.exp(-dx*dx/denom);
      }
      for (let r=0; r<gridRows; r++) {
        const dy = north-(r+.5)*heatHeight/gridRows-py;
        const yKernel = Math.exp(-dy*dy/denom);
        for (let c=0; c<cols; c++) samples[r*cols+c] += yKernel*xKernel[c];
      }
    }
    const rgb = parseInt(palette.density.slice(1),16);
    const bitmap = context.createImageData(cols,gridRows);
    samples.forEach((sum,i) => {
      bitmap.data[4*i] = rgb>>16; bitmap.data[4*i+1] = (rgb>>8)&255; bitmap.data[4*i+2] = rgb&255;
      bitmap.data[4*i+3] = Math.round(160*Math.sqrt(sum/points.length));
    });
    context.putImageData(bitmap,0,0);
    heatMaps[key] = {frame,color:palette.density,canvas};
    return canvas;
  }
  function draw(key, canvas, ctx) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    const pixelW = Math.round(width*ratio), pixelH = Math.round(height*ratio);
    if (canvas.width !== pixelW || canvas.height !== pixelH) {
      canvas.width = pixelW; canvas.height = pixelH;
    }
    ctx.setTransform(pixelW/width,0,0,pixelH/height,0,0);
    ctx.fillStyle = palette.bg;
    ctx.fillRect(0,0,width,height);
    const compact = width < 230;
    const left = compact ? 19 : 26, right = width-7, top = 7, bottom = height-(compact ? 16 : 22);
    const cx = (boundMin[0]+boundMax[0])/2, cy = (boundMin[1]+boundMax[1])/2;
    const unit = Math.min((right-left)/(boundMax[0]-boundMin[0]+1),
      (bottom-top)/(boundMax[1]-boundMin[1]+1));
    const x = value => (left+right)/2 + (value-cx)*unit;
    const y = value => (top+bottom)/2 - (value-cy)*unit;
    const inc = Math.max(1,Math.ceil((compact ? 27 : 43)/unit));
    const xmin = cx-(right-left)/(2*unit), xmax = 2*cx-xmin;
    const ymin = cy-(bottom-top)/(2*unit), ymax = 2*cy-ymin;
    const frames = data[key].positions, points = frames[frame];
    ctx.save();
    ctx.beginPath(); ctx.rect(left,top,right-left,bottom-top); ctx.clip();
    ctx.drawImage(heatMap(key,points),x(west),y(north),heatWidth*unit,heatHeight*unit);
    ctx.restore();
    ctx.font = (compact ? 9 : 11) + "px system-ui,sans-serif";
    ctx.lineWidth = 1;
    ctx.fillStyle = palette.muted;
    ctx.strokeStyle = palette.grid;
    ctx.beginPath();
    ctx.textAlign = "center";
    for (let tick = Math.ceil(xmin/inc)*inc; tick <= xmax; tick += inc) {
      ctx.moveTo(x(tick),top); ctx.lineTo(x(tick),bottom);
      ctx.fillText(tick,x(tick),bottom+12);
    }
    ctx.textAlign = "right";
    for (let tick = Math.ceil(ymin/inc)*inc; tick <= ymax; tick += inc) {
      ctx.moveTo(left,y(tick)); ctx.lineTo(right,y(tick));
      ctx.fillText(tick,left-3,y(tick)+3);
    }
    ctx.stroke();
    ctx.strokeStyle = palette[key]; ctx.lineWidth = compact ? .65 : 1.1;
    ctx.globalAlpha = .36; ctx.beginPath();
    // Show a fixed subset of trails so dense regions remain legible.
    for (let i = 0; i < points.length; i += Math.ceil(points.length/12)) {
      const first = Math.max(0,frame-6);
      ctx.moveTo(x(frames[first][i][0]),y(frames[first][i][1]));
      for (let f=first+1; f<=frame; f++) ctx.lineTo(x(frames[f][i][0]),y(frames[f][i][1]));
    }
    ctx.stroke();
    const radius = compact ? 1.65 : 2.6;
    ctx.globalAlpha = .72; ctx.fillStyle = palette[key];
    for (const [px,py] of points) {
      ctx.beginPath(); ctx.arc(x(px),y(py),radius,0,Math.PI*2); ctx.fill();
    }
    ctx.globalAlpha = 1; ctx.strokeStyle = palette.ink; ctx.lineWidth = compact ? 1.25 : 2;
    ctx.beginPath();
    for (let i=0;i<=frame;i++) {
      const [px,py] = centers[key][i];
      if (i===0) ctx.moveTo(x(px),y(py)); else ctx.lineTo(x(px),y(py));
    }
    ctx.stroke();
    const mark = compact ? 3.4 : 5, sx=x(data.start[0]), sy=y(data.start[1]);
    const tx=x(data.target[0]), ty=y(data.target[1]);
    ctx.beginPath(); ctx.arc(sx,sy,mark,0,Math.PI*2);
    ctx.moveTo(tx-mark,ty-mark); ctx.lineTo(tx+mark,ty+mark);
    ctx.moveTo(tx-mark,ty+mark); ctx.lineTo(tx+mark,ty-mark); ctx.stroke();
  }
  function redraw() { policies.forEach((key,i) => draw(key,maps[i],contexts[i])); }
  function seek(nextFrame) {
    frame = nextFrame; slider.value = frame;
    const stamp = Number(data.times[frame]).toFixed(2);
    time.textContent = stamp;
    slider.setAttribute("aria-valuetext","时间 " + stamp + "，共 5");
    for (const row of rows) {
      const metric = row.dataset.metric;
      policies.forEach((key,i) => {
        const value = metric === "proximity" ? proximity[key][frame] : data[key][metric][frame];
        row.cells[i+1].textContent = value.toFixed(metric === "proximity" ? 3 : 2);
      });
    }
    redraw();
  }
  function stop() {
    if (animation) cancelAnimationFrame(animation);
    animation = 0;
    play.textContent = frame === last ? "播放全程" : "播放";
  }
  play.addEventListener("click",() => {
    if (animation) { stop(); return; }
    if (frame === last) seek(0);
    const started = performance.now(), from = frame;
    play.textContent = "暂停";
    function advance(now) {
      const elapsed = Math.max(0,now-started);
      const next = Math.min(last,from+Math.floor(elapsed/125));
      if (next !== frame) seek(next);
      if (frame === last) stop(); else animation = requestAnimationFrame(advance);
    }
    animation = requestAnimationFrame(advance);
  });
  figure.querySelector("[data-reset]").addEventListener("click",() => { seek(0); stop(); });
  slider.addEventListener("input",() => { seek(Number(slider.value)); stop(); });
  document.addEventListener("visibilitychange",() => { if (document.hidden) stop(); });
  figure.querySelector(".mf-replay__interactive").hidden = false;
  const video = figure.querySelector("video");
  video.pause(); video.hidden = true;
  seek(last);
  if (window.ResizeObserver) new ResizeObserver(redraw).observe(figure.querySelector(".mf-replay__maps"));
  else window.addEventListener("resize",redraw);
  new MutationObserver(() => { updatePalette(); redraw(); }).observe(document.documentElement,
    { attributes: true, attributeFilter: ["data-theme"] });
})();
