// Used by tests/test_web_parity.py: node web/node_harness.js web/mel.json in.f32 out.f32
const fs = require("fs");
const dsp = require("./dsp.js");
const [melPath, inPath, outPath] = process.argv.slice(2);
const mel = dsp.decodeMel(JSON.parse(fs.readFileSync(melPath, "utf8")));
const buf = fs.readFileSync(inPath);
const wave = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
fs.writeFileSync(outPath, Buffer.from(dsp.logmel(wave, mel).buffer));
