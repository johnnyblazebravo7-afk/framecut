// Framecut AI voice worker — runs the Kokoro-82M text-to-speech model on-device.
// Text normalisation + phonemisation adapted from kokoro-js (Apache-2.0, © hexgrad / Xenova).
// Inference: onnxruntime-web (MIT). Model: Kokoro-82M v1.0 int8 (Apache-2.0).
import * as ort from './ort.wasm.min.mjs';
import { phonemize as l } from './phonemizer.js';

const BASE = new URL('./', import.meta.url).href;
ort.env.wasm.wasmPaths = BASE;
// multi-threaded inference when the page is cross-origin isolated (the local server enables this)
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
ort.env.wasm.proxy = false;

const PART_BYTES = [18500000, 18500000, 18500000, 18500000, 18361271];
const MODEL_PARTS = 5, MODEL_BYTES = 92361271, SR = 24000, STYLE = 256, MAX_TOK = 510;
const VOCAB = {";": 1, ":": 2, ",": 3, ".": 4, "!": 5, "?": 6, "—": 9, "…": 10, "\"": 11, "(": 12, ")": 13, "“": 14, "”": 15, " ": 16, "̃": 17, "ʣ": 18, "ʥ": 19, "ʦ": 20, "ʨ": 21, "ᵝ": 22, "ꭧ": 23, "A": 24, "I": 25, "O": 31, "Q": 33, "S": 35, "T": 36, "W": 39, "Y": 41, "ᵊ": 42, "a": 43, "b": 44, "c": 45, "d": 46, "e": 47, "f": 48, "h": 50, "i": 51, "j": 52, "k": 53, "l": 54, "m": 55, "n": 56, "o": 57, "p": 58, "q": 59, "r": 60, "s": 61, "t": 62, "u": 63, "v": 64, "w": 65, "x": 66, "y": 67, "z": 68, "ɑ": 69, "ɐ": 70, "ɒ": 71, "æ": 72, "β": 75, "ɔ": 76, "ɕ": 77, "ç": 78, "ɖ": 80, "ð": 81, "ʤ": 82, "ə": 83, "ɚ": 85, "ɛ": 86, "ɜ": 87, "ɟ": 90, "ɡ": 92, "ɥ": 99, "ɨ": 101, "ɪ": 102, "ʝ": 103, "ɯ": 110, "ɰ": 111, "ŋ": 112, "ɳ": 113, "ɲ": 114, "ɴ": 115, "ø": 116, "ɸ": 118, "θ": 119, "œ": 120, "ɹ": 123, "ɾ": 125, "ɻ": 126, "ʁ": 128, "ɽ": 129, "ʂ": 130, "ʃ": 131, "ʈ": 132, "ʧ": 133, "ʊ": 135, "ʋ": 136, "ʌ": 138, "ɣ": 139, "ɤ": 140, "χ": 142, "ʎ": 143, "ʒ": 147, "ʔ": 148, "ˈ": 156, "ˌ": 157, "ː": 158, "ʰ": 162, "ʲ": 164, "↓": 169, "→": 171, "↗": 172, "↘": 173, "ᵻ": 177};

// ---- text → phonemes (from kokoro-js) ----
function o(e){if(e.includes("."))return e;if(e.includes(":")){let[a,t]=e.split(":").map(Number);return 0===t?`${a} o'clock`:t<10?`${a} oh ${t}`:`${a} ${t}`}let a=parseInt(e.slice(0,4),10);if(a<1100||a%1e3<10)return e;let t=e.slice(0,2),r=parseInt(e.slice(2,4),10),n=e.endsWith("s")?"s":"";if(a%1e3>=100&&a%1e3<=999){if(0===r)return`${t} hundred${n}`;if(r<10)return`${t} oh ${r}${n}`}return`${t} ${r}${n}`}function c(e){const a="$"===e[0]?"dollar":"pound";if(isNaN(Number(e.slice(1))))return`${e.slice(1)} ${a}s`;if(!e.includes(".")){let t="1"===e.slice(1)?"":"s";return`${e.slice(1)} ${a}${t}`}const[t,r]=e.slice(1).split("."),n=parseInt(r.padEnd(2,"0"),10);return`${t} ${a}${"1"===t?"":"s"} and ${n} ${"$"===e[0]?1===n?"cent":"cents":1===n?"penny":"pence"}`}function g(e){let[a,t]=e.split(".");return`${a} point ${t.split("").join(" ")}`}const u=new RegExp(`(\\s*[${d=';:,.!?¡¿—…"«»“”(){}[]',d.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")}]+\\s*)+`,"g");var d;async function m(e,a="a",t=!0){t&&(e=function(e){return e.replace(/[‘’]/g,"'").replace(/«/g,"“").replace(/»/g,"”").replace(/[“”]/g,'"').replace(/\(/g,"«").replace(/\)/g,"»").replace(/、/g,", ").replace(/。/g,". ").replace(/！/g,"! ").replace(/，/g,", ").replace(/：/g,": ").replace(/；/g,"; ").replace(/？/g,"? ").replace(/[^\S \n]/g," ").replace(/  +/," ").replace(/(?<=\n) +(?=\n)/g,"").replace(/\bD[Rr]\.(?= [A-Z])/g,"Doctor").replace(/\b(?:Mr\.|MR\.(?= [A-Z]))/g,"Mister").replace(/\b(?:Ms\.|MS\.(?= [A-Z]))/g,"Miss").replace(/\b(?:Mrs\.|MRS\.(?= [A-Z]))/g,"Mrs").replace(/\betc\.(?! [A-Z])/gi,"etc").replace(/\b(y)eah?\b/gi,"$1e'a").replace(/\d*\.\d+|\b\d{4}s?\b|(?<!:)\b(?:[1-9]|1[0-2]):[0-5]\d\b(?!:)/g,o).replace(/(?<=\d),(?=\d)/g,"").replace(/[$£]\d+(?:\.\d+)?(?: hundred| thousand| (?:[bm]|tr)illion)*\b|[$£]\d+\.\d\d?\b/gi,c).replace(/\d*\.\d+/g,g).replace(/(?<=\d)-(?=\d)/g," to ").replace(/(?<=\d)S/g," S").replace(/(?<=[BCDFGHJ-NP-TV-Z])'?s\b/g,"'S").replace(/(?<=X')S\b/g,"s").replace(/(?:[A-Za-z]\.){2,} [a-z]/g,(e=>e.replace(/\./g,"-"))).replace(/(?<=[A-Z])\.(?=[A-Z])/gi,"-").trim()}(e));const r=function(e,a){const t=[];let r=0;for(const n of e.matchAll(a)){const a=n[0];r<n.index&&t.push({match:!1,text:e.slice(r,n.index)}),a.length>0&&t.push({match:!0,text:a}),r=n.index+a.length}return r<e.length&&t.push({match:!1,text:e.slice(r)}),t}(e,u),n="a"===a?"en-us":"en",s=(await Promise.all(r.map((async({match:e,text:a})=>e?a:(await l(a,n)).join(" "))))).join("");let i=s.replace(/kəkˈoːɹoʊ/g,"kˈoʊkəɹoʊ").replace(/kəkˈɔːɹəʊ/g,"kˈəʊkəɹəʊ").replace(/ʲ/g,"j").replace(/r/g,"ɹ").replace(/x/g,"k").replace(/ɬ/g,"l").replace(/(?<=[a-zɹː])(?=hˈʌndɹɪd)/g," ").replace(/ z(?=[;:,.!?¡¿—…"«»“” ]|$)/g,"z");return"a"===a&&(i=i.replace(/(?<=nˈaɪn)ti(?!ː)/g,"di")),i.trim()}

// ---- model loading (with IndexedDB cache) ----
function idb(){
  return new Promise((res, rej) => {
    const r = indexedDB.open('framecut-tts', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('files');
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
}
async function cacheGet(key){
  try { const db = await idb(); return await new Promise(res => { const q = db.transaction('files').objectStore('files').get(key); q.onsuccess = () => res(q.result || null); q.onerror = () => res(null); }); }
  catch(e){ return null; }
}
async function cachePut(key, val){
  try { const db = await idb(); await new Promise(res => { const t = db.transaction('files', 'readwrite'); t.objectStore('files').put(val, key); t.oncomplete = res; t.onerror = res; t.onabort = res; }); }
  catch(e){}
}
async function fetchModel(){
  const cached = await cacheGet('kokoro-v1-int8b');
  if(cached && cached.byteLength === MODEL_BYTES){ post({ type:'progress', loaded:MODEL_BYTES, total:MODEL_BYTES, cached:true }); return new Uint8Array(cached); }
  const out = new Uint8Array(MODEL_BYTES); let off = 0;
  for(let i = 0; i < MODEL_PARTS; i++){
    const r = await fetch(`${BASE}model/kokoro-${i}.bin`);
    if(!r.ok) throw new Error(`Model download failed (part ${i + 1}: HTTP ${r.status})`);
    const rd = r.body.getReader(); let skip = 0, partStart = off, partLen = PART_BYTES[i];
    for(;;){
      const { done, value } = await rd.read(); if(done) break;
      let chunk = value;
      if(skip){ const k = Math.min(skip, chunk.length); chunk = chunk.subarray(k); skip -= k; }
      const room = partStart + partLen - off; if(chunk.length > room) chunk = chunk.subarray(0, room);
      out.set(chunk, off); off += chunk.length;
      post({ type:'progress', loaded:off, total:MODEL_BYTES });
    }
  }
  if(off !== MODEL_BYTES) throw new Error('Model download was incomplete');
  cachePut('kokoro-v1-int8b', out.buffer.slice(0));
  return out;
}

let session = null, loading = null;
const voices = new Map();
function post(m, t){ self.postMessage(m, t || []); }
async function load(){
  if(session) return session;
  if(!loading) loading = (async () => {
    const bytes = await fetchModel();
    post({ type:'status', text:'Starting voice engine…' });
    session = await ort.InferenceSession.create(bytes, { executionProviders:['wasm'], graphOptimizationLevel:'all' });
    return session;
  })().catch(e => { loading = null; throw e; });
  return loading;
}
async function voice(id){
  if(voices.has(id)) return voices.get(id);
  const r = await fetch(`${BASE}voices/${id}.bin`); if(!r.ok) throw new Error('Voice not found: ' + id);
  const v = new Float32Array(await r.arrayBuffer()); voices.set(id, v); return v;
}

// ---- sentence splitting + token chunking ----
function sentences(text){
  const out = [];
  for(const para of text.split(/\n+/)){
    const p = para.trim(); if(!p) continue;
    const parts = p.match(/[^.!?…]+(?:[.!?…]+["'”’)\]]*|$)/g) || [p];
    let buf = '';
    for(const s of parts){
      const t = s.trim(); if(!t) continue;
      // keep abbreviations / very short fragments attached to the next sentence
      if(buf && buf.length < 12) buf += ' ' + t; else { if(buf) out.push(buf); buf = t; }
    }
    if(buf) out.push(buf);
  }
  return out;
}
function tokenize(ph){ const t = []; for(const ch of ph){ const id = VOCAB[ch]; if(id !== undefined) t.push(id); } return t; }
function chunkTokens(ph){
  // split phoneme string at spaces so each chunk stays under the model's 510-token window
  const words = ph.split(' '), chunks = []; let cur = '';
  for(const w of words){
    const next = cur ? cur + ' ' + w : w;
    if(tokenize(next).length > MAX_TOK - 2 && cur){ chunks.push(cur); cur = w; } else cur = next;
  }
  if(cur) chunks.push(cur);
  return chunks.map(tokenize).filter(t => t.length);
}
async function synth(tokens, v, speed){
  const n = Math.min(tokens.length, 509);
  const style = v.slice(n * STYLE, (n + 1) * STYLE);
  const ids = new BigInt64Array(tokens.length + 2); tokens.forEach((t, i) => ids[i + 1] = BigInt(t));
  const out = await session.run({
    tokens: new ort.Tensor('int64', ids, [1, ids.length]),
    style: new ort.Tensor('float32', style, [1, STYLE]),
    speed: new ort.Tensor('float32', new Float32Array([speed]), [1]),
  });
  return out.audio.data;
}
function trimSilence(a){
  let s = 0, e = a.length - 1; const th = 0.01;
  while(s < e && Math.abs(a[s]) < th) s++;
  while(e > s && Math.abs(a[e]) < th) e--;
  s = Math.max(0, s - Math.round(SR * 0.04)); e = Math.min(a.length - 1, e + Math.round(SR * 0.08));
  return a.slice(s, e + 1);
}

self.onmessage = async ({ data:m }) => {
  try {
    if(m.type === 'load'){ await load(); post({ type:'ready' }); return; }
    if(m.type === 'generate'){
      await load();
      const v = await voice(m.voice), lang = m.voice[0] === 'b' ? 'b' : 'a';
      const list = sentences(m.text);
      if(!list.length) throw new Error('Write a script first');
      const t0 = performance.now();
      for(let i = 0; i < list.length; i++){
        const ph = await m_(list[i], lang);
        const parts = [];
        for(const tk of chunkTokens(ph)) parts.push(await synth(tk, v, m.speed));
        let len = parts.reduce((a, p) => a + p.length, 0); const audio = new Float32Array(len); let o = 0;
        for(const p of parts){ audio.set(p, o); o += p.length; }
        const trimmed = trimSilence(audio);
        post({ type:'segment', id:m.id, i, n:list.length, text:list[i], audio:trimmed, sr:SR }, [trimmed.buffer]);
      }
      post({ type:'done', id:m.id, ms:performance.now() - t0 });
    }
  } catch(e){ post({ type:'error', id:m.id, message:(e && e.message) || String(e) }); }
};
const m_ = (t, lang) => m(t, lang);
