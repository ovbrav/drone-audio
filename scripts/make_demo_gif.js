// Record the browser demo playing examples/scene.wav and turn it into docs/demo.gif.
//   python -m http.server -d web 8765 &      (after scripts/build_web.py)
//   node scripts/make_demo_gif.js            (needs playwright + ffmpeg)
const { chromium } = require("playwright");
const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

const URL = process.env.DEMO_URL || "http://localhost:8765/";
const OUT = path.join(__dirname, "..", "docs", "demo.gif");
const SECONDS = 31;

(async () => {
  const tmp = fs.mkdtempSync("/tmp/demo-");
  const browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required"] });
  const ctx = await browser.newContext({ viewport: { width: 960, height: 720 }, deviceScaleFactor: 1,
    recordVideo: { dir: tmp, size: { width: 960, height: 720 } } });
  const page = await ctx.newPage();
  await page.goto(URL);
  await page.waitForFunction(() => document.getElementById("state").textContent.startsWith("Ready"));
  await page.evaluate(() => {               // frame the demo: hide the long text below the panel
    document.querySelectorAll("h2, h2 ~ *").forEach((e) => (e.style.display = "none"));
  });
  await page.click("text=Mixed scene");
  await page.waitForTimeout(SECONDS * 1000);
  const video = await page.video().path();
  await ctx.close();
  await browser.close();
  const skip = Math.max(0, (await getDuration(video)) - SECONDS).toFixed(2);
  const filters = "fps=10,scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4";
  execFileSync("ffmpeg", ["-y", "-ss", skip, "-i", video, "-vf", filters, "-loop", "0", OUT], { stdio: "inherit" });
  console.log("wrote", OUT, (fs.statSync(OUT).size / 1e6).toFixed(1), "MB");
})();

function getDuration(file) {
  const out = execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", file]);
  return parseFloat(out.toString());
}
