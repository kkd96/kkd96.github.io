/* Render the same charts as the article. Requires Playwright, Chromium and ffmpeg.
   node render_movie.cjs [replay.json] [output-directory]
   Optional environment: PLAYWRIGHT_MODULE, BROWSER_PATH, FFMPEG_PATH, H264_ENCODER. */
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { createHash } = require("node:crypto");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const source = process.argv[2] || path.join(__dirname,"replay.json");
const out = path.resolve(process.argv[3] || __dirname);
const dataText = fs.readFileSync(source,"utf8"), data = JSON.parse(dataText);
const css = fs.readFileSync(path.join(__dirname,"replay.css"),"utf8");
const js = fs.readFileSync(path.join(__dirname,"replay.js"),"utf8");
const standaloneInclude = path.join(__dirname,"mean-field-crowd-replay.html");
const include = fs.readFileSync(fs.existsSync(standaloneInclude) ? standaloneInclude
  : path.join(__dirname,"../../_includes/mean-field-crowd-replay.html"),"utf8");
const chart = include.replace(/<link[^>]+>/,"").replace(/<script[^>]*><\/script>/,"")
  .replace(/<video[\s\S]*?<\/video>/,'<video></video>')
  .replace(/data-source="[^"]+"/,'data-source="data:application/json;base64,'+Buffer.from(dataText).toString("base64")+'"');
const filmStyle = `
  *{box-sizing:border-box}html,body{margin:0;background:#fffefa;font:20px "Microsoft YaHei","Noto Sans CJK SC",sans-serif}
  .mf-replay{margin:0;border:none;padding:20px 44px 14px}
  .mf-replay figcaption{font-size:32px;line-height:1.35;margin-bottom:8px}
  .mf-replay .mf-replay__head{align-items:center;margin-bottom:8px}
  .mf-replay .mf-replay__legend,.mf-replay .mf-replay__time{font-size:18px}
  .mf-replay__time strong{font-size:25px}.mf-replay__map h4{font-size:22px;padding:7px 14px}
  .mf-replay__map canvas{width:100%;height:345px;aspect-ratio:auto}
  .mf-replay__transport,.mf-replay__video,.mf-replay__downloads{display:none!important}
  .mf-replay .mf-replay__metrics{font-size:19px;margin:8px 0}
  .mf-replay__metrics th,.mf-replay__metrics td{padding:3px 12px;line-height:1.45}
  .mf-replay .mf-replay__note{font-size:16px}
  .film-source{font-size:15px;color:#52635d;margin:0 44px;border-top:1px solid #dce3de;padding-top:6px}
`;
const doc = '<!doctype html><meta charset="utf-8"><style>'+css+filmStyle+'</style>'+chart
  +'<p class="film-source">Wei、Yu 与 Yuan 第 6.2 节 · 独立复现实验　|　每组 '+data.mfg.positions[0].length+' 名个体　|　评估种子 '+data.seed+'</p><script>'+js+'</script>';

async function render() {
  fs.mkdirSync(out,{recursive:true});
  const browser = await chromium.launch({headless:true,executablePath:process.env.BROWSER_PATH || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:800},deviceScaleFactor:1});
    await page.setContent(doc);
    await page.locator(".mf-replay__interactive:not([hidden])").waitFor();
    await page.evaluate(() => document.fonts.ready);
    if (await page.locator(".film-source").evaluate(el=>el.getBoundingClientRect().bottom)>800) {
      throw Error("Movie content exceeds its viewport");
    }
    await page.screenshot({path:path.join(out,"crowd-poster.png")});
    const codec = process.env.H264_ENCODER || "libx264";
    const quality = codec === "libx264" ? ["-crf","19"] : ["-b:v","5M"];
    const fingerprint = createHash("sha256").update(dataText).digest("hex");
    const args = ["-hide_banner","-loglevel","error","-y","-f","image2pipe","-framerate","8","-i","-",
      "-an","-c:v",codec,...quality,"-r","24","-pix_fmt","yuv420p","-movflags","+faststart",
      "-metadata","comment=replay.json SHA-256 "+fingerprint,path.join(out,"crowd-replay.mp4")];
    const encoder = spawn(process.env.FFMPEG_PATH || "ffmpeg",args,{stdio:["pipe","ignore","inherit"]});
    const completion = once(encoder,"close");
    try {
      for (let i=0;i<data.times.length;i++) {
        await page.locator("#mf-replay-frame").evaluate((input,value) => {
          input.value=value; input.dispatchEvent(new Event("input"));
        },String(i));
        const image = await page.screenshot();
        const repeats = i===0 ? 8 : i===data.times.length-1 ? 16 : 1;
        for (let j=0;j<repeats;j++) {
          if (!encoder.stdin.write(image)) await once(encoder.stdin,"drain");
        }
      }
    } finally { encoder.stdin.end(); }
    const [code] = await completion;
    if (code !== 0) throw Error("ffmpeg exited with status "+code);
  } finally { await browser.close(); }
}
render().catch(error => { console.error(error); process.exitCode=1; });
