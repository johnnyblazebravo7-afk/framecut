// Framecut auto-captions worker — runs Whisper speech recognition on-device with transformers.js.
// Models download once from Hugging Face (or a local ./models copy if one exists) and are cached by the browser.
// transformers.js: use the bundled copy if present (download version), otherwise the official npm build via jsDelivr
let T;
try { T = await import('../transformers.min.js'); }
catch(e){ T = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js'); }
const { pipeline, env } = T;

const BASE = new URL('./', import.meta.url).href;
env.backends.onnx.wasm.wasmPaths = BASE;   // ort-wasm-simd-threaded.jsep.{mjs,wasm} ship next to this file
env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
env.allowLocalModels = false;
env.allowRemoteModels = true;   // models come from huggingface.co and are cached by the browser

const MODELS = { fast:'Xenova/whisper-tiny', accurate:'Xenova/whisper-base' };
const SR = 16000;
const pipes = new Map();
const post = (m, t) => self.postMessage(m, t || []);

async function getPipe(kind){
  const name = MODELS[kind] || MODELS.fast;
  if(pipes.has(name)) return pipes.get(name);
  const files = new Map();
  const p = pipeline('automatic-speech-recognition', name, {
    dtype:'q8', device:'wasm',
    progress_callback: e => {
      if(e.status === 'progress' && e.total){ files.set(e.file, [e.loaded, e.total]); let l = 0, t = 0; for(const [a, b] of files.values()){ l += a; t += b; } post({ type:'progress', loaded:l, total:t }); }
      else if(e.status === 'ready') post({ type:'status', text:'Speech model ready' });
    },
  });
  pipes.set(name, p);
  try { return await p; } catch(e){ pipes.delete(name); throw e; }
}

// split long audio into ≤ 28 s pieces, cutting at the quietest moment so words aren't chopped
function pieces(a){
  const out = [], maxL = 28 * SR, minL = 18 * SR, win = Math.round(0.05 * SR);
  let s = 0;
  while(s < a.length){
    if(a.length - s <= maxL){ out.push([s, a.length]); break; }
    let best = s + maxL, bestE = Infinity;
    for(let p = s + minL; p + win < s + maxL; p += win){
      let e = 0; for(let i = p; i < p + win; i++) e += a[i] * a[i];
      if(e < bestE){ bestE = e; best = p + (win >> 1); }
    }
    out.push([s, best]); s = best;
  }
  return out;
}
const rms = (a, s, e) => { let x = 0; for(let i = s; i < e; i += 4) x += a[i] * a[i]; return Math.sqrt(x / Math.max(1, (e - s) / 4)); };

self.onmessage = async ({ data:m }) => {
  if(m.type !== 'transcribe') return;
  if(m.hub){ env.remoteHost = m.hub; env.remotePathTemplate = '{model}/'; } // testing: serve models from another host
  try {
    const asr = await getPipe(m.model);
    const audio = m.audio, parts = pieces(audio), segs = [];
    const opts = { return_timestamps:true, task:'transcribe' };
    if(m.language && m.language !== 'auto') opts.language = m.language;
    for(let k = 0; k < parts.length; k++){
      const [s, e] = parts[k];
      post({ type:'step', i:k, n:parts.length });
      if(rms(audio, s, e) < 0.003) continue;          // silent piece: skip (Whisper hallucinates on silence)
      const out = await asr(audio.subarray(s, e), opts);
      const off = s / SR, len = (e - s) / SR;
      for(const ch of (out.chunks || [])){
        const text = (ch.text || '').trim(); if(!text) continue;
        let [a, b] = ch.timestamp || [0, null];
        if(a == null) a = 0; if(b == null || b <= a) b = Math.min(len, a + Math.max(1, text.length / 14));
        segs.push({ start:off + a, end:off + Math.min(b, len), text });
      }
    }
    post({ type:'done', id:m.id, segs });
  } catch(e){ post({ type:'error', id:m.id, message:(e && e.message) || String(e) }); }
};
