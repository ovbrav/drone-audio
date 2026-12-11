// Log-mel features in plain JavaScript, matching droneaudio/features.py.
// Works in the browser (window.DroneDSP) and in Node (module.exports) for the parity test.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.DroneDSP = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const SR = 16000, WIN = 16000, N_FFT = 512, HOP = 160, EPS = 1e-6;
  const TARGET_DB = -20, MAX_GAIN_DB = 50; // loudness normalisation, as in features.py
  const N_FRAMES = 1 + Math.floor((WIN - N_FFT) / HOP); // 97
  const N_BINS = N_FFT / 2 + 1;

  const hann = new Float32Array(N_FFT);
  for (let n = 0; n < N_FFT; n++) hann[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT);

  // Iterative radix-2 FFT tables.
  const LOG2 = Math.log2(N_FFT);
  const rev = new Uint16Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    let r = 0;
    for (let b = 0; b < LOG2; b++) r |= ((i >> b) & 1) << (LOG2 - 1 - b);
    rev[i] = r;
  }
  const cosT = new Float64Array(N_FFT / 2), sinT = new Float64Array(N_FFT / 2);
  for (let i = 0; i < N_FFT / 2; i++) {
    cosT[i] = Math.cos((2 * Math.PI * i) / N_FFT);
    sinT[i] = -Math.sin((2 * Math.PI * i) / N_FFT);
  }
  const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);

  function powerSpectrum(frame, out) {
    for (let i = 0; i < N_FFT; i++) { re[rev[i]] = frame[i]; im[rev[i]] = 0; }
    for (let size = 2; size <= N_FFT; size <<= 1) {
      const half = size >> 1, step = N_FFT / size;
      for (let start = 0; start < N_FFT; start += size) {
        for (let k = 0; k < half; k++) {
          const c = cosT[k * step], s = sinT[k * step];
          const a = start + k, b = a + half;
          const tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
          re[b] = re[a] - tr; im[b] = im[a] - ti;
          re[a] += tr; im[a] += ti;
        }
      }
    }
    for (let k = 0; k < N_BINS; k++) out[k] = re[k] * re[k] + im[k] * im[k];
  }

  // mel: { n_mels, data: flat Float32Array (n_mels * N_BINS) }
  function logmel(wave, mel, offset) {
    offset = offset || 0;
    const M = mel.n_mels, W = mel.data;
    const out = new Float32Array(M * N_FRAMES); // row-major (mel, frame), like numpy
    const frame = new Float64Array(N_FFT), pw = new Float64Array(N_BINS);
    let ss = 0;
    for (let i = 0; i < WIN; i++) ss += wave[offset + i] * wave[offset + i];
    const rmsDb = 10 * Math.log10(ss / WIN + 1e-12);
    const gain = Math.fround(Math.pow(10, Math.min(TARGET_DB - rmsDb, MAX_GAIN_DB) / 20));
    for (let t = 0; t < N_FRAMES; t++) {
      const s = offset + t * HOP;
      for (let n = 0; n < N_FFT; n++) frame[n] = Math.fround(wave[s + n] * gain) * hann[n];
      powerSpectrum(frame, pw);
      for (let m = 0; m < M; m++) {
        let acc = 0;
        const row = m * N_BINS;
        for (let k = 0; k < N_BINS; k++) acc += pw[k] * W[row + k];
        out[m * N_FRAMES + t] = Math.log(acc + EPS);
      }
    }
    return out;
  }

  function decodeMel(json) {
    const bin = typeof atob === "function" ? atob(json.data_b64) : Buffer.from(json.data_b64, "base64").toString("binary");
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return { n_mels: json.n_mels, data: new Float32Array(bytes.buffer) };
  }

  return { SR, WIN, N_FFT, HOP, N_FRAMES, N_BINS, logmel, decodeMel };
});
