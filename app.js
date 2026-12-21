// MoodBeatz web: emotion detection runs fully in the browser.
// Pipeline (same as the original Python app):
//   mirrored webcam frame -> MediaPipe Holistic -> 1020 landmark features -> 3-layer neural network -> mood

// Add an entry here when you train a new mood (optional: unknown moods still work with defaults)
const MOODS = {
  happy:     { emoji: "😊", sub: "Bright, upbeat picks coming up", query: "happy" },
  sad:       { emoji: "😢", sub: "Soft, soulful songs to sit with", query: "sad" },
  rock:      { emoji: "🤘", sub: "Loud, high-energy tracks",        query: "rock" },
  angry:     { emoji: "😠", sub: "Intense tracks to let it out",    query: "angry intense" },
  surprised: { emoji: "😮", sub: "Unexpected picks, just for you",  query: "surprising" },
  calm:      { emoji: "😌", sub: "Slow, peaceful songs to unwind",  query: "calm relaxing" },
  neutral:   { emoji: "🙂", sub: "A balanced mix for any moment",  query: "chill" },
};
const moodInfo = (label) => MOODS[label] || { emoji: "🎵", sub: `Your ${label} mix is ready`, query: label };
const LANGS = ["English", "Tamil", "Hindi", "Telugu", "Malayalam", "Spanish", "Korean", "Other"];
const SMOOTH_FRAMES = 8;      // average predictions over recent frames to avoid flicker
const MIN_CONFIDENCE = 0.55;  // below this we keep showing the previous stable mood

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
const proc = document.createElement("canvas"), pctx = proc.getContext("2d");

let model = null, holistic = null, stream = null, running = false, busy = false;
let history = [], currentMood = null, lastFace = 0, language = "English";
const crop = { x: 0, y: 0, w: 640, h: 480 };

/* ---------------- model (exported from the original Keras model.h5) ---------------- */
async function loadModel() {
  const meta = await (await fetch("model/model.json", { cache: "no-cache" })).json();
  const buf = await (await fetch("model/weights.bin", { cache: "no-cache" })).arrayBuffer();
  let off = 0;
  const layers = meta.layers.map((l) => {
    const W = new Float32Array(buf, off, l.in * l.out); off += l.in * l.out * 4;
    const b = new Float32Array(buf, off, l.out);         off += l.out * 4;
    return { ...l, W, b };
  });
  return { labels: meta.labels, layers };
}

function predict(x) {
  let h = Float32Array.from(x);
  for (const L of model.layers) {
    const out = new Float32Array(L.out);
    out.set(L.b);
    for (let i = 0; i < L.in; i++) {
      const v = h[i]; if (v === 0) continue;
      const row = i * L.out;
      for (let j = 0; j < L.out; j++) out[j] += v * L.W[row + j];
    }
    if (L.act === "relu") for (let j = 0; j < L.out; j++) out[j] = out[j] > 0 ? out[j] : 0;
    else { // softmax
      const m = Math.max(...out); let s = 0;
      for (let j = 0; j < L.out; j++) { out[j] = Math.exp(out[j] - m); s += out[j]; }
      for (let j = 0; j < L.out; j++) out[j] /= s;
    }
    h = out;
  }
  return Array.from(h);
}

/* Same feature layout as data_collection.py: face points relative to point 1, hands relative to point 8 */
function features(res) {
  const f = [], face = res.faceLandmarks;
  for (let i = 0; i < 468; i++) { f.push(face[i].x - face[1].x, face[i].y - face[1].y); }
  for (const hand of [res.leftHandLandmarks, res.rightHandLandmarks]) {
    if (hand) for (const p of hand) f.push(p.x - hand[8].x, p.y - hand[8].y);
    else for (let i = 0; i < 42; i++) f.push(0);
  }
  return f;
}

/* ---------------- drawing ---------------- */
const HAND = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
function accent() { return getComputedStyle(document.body).getPropertyValue("--a1").trim() || "#ff7a59"; }

function draw(res) {
  const w = overlay.width, h = overlay.height;
  octx.clearRect(0, 0, w, h);
  const c = accent();
  if (res.faceLandmarks) {
    octx.fillStyle = "rgba(255,255,255,.55)";
    for (let i = 0; i < res.faceLandmarks.length; i += 2) {
      const p = res.faceLandmarks[i];
      octx.fillRect(p.x * w - 1, p.y * h - 1, 2, 2);
    }
  }
  for (const hand of [res.leftHandLandmarks, res.rightHandLandmarks]) {
    if (!hand) continue;
    octx.strokeStyle = c; octx.lineWidth = 3; octx.lineCap = "round";
    octx.beginPath();
    for (const [a, b] of HAND) { octx.moveTo(hand[a].x * w, hand[a].y * h); octx.lineTo(hand[b].x * w, hand[b].y * h); }
    octx.stroke();
    octx.fillStyle = "#fff";
    for (const p of hand) { octx.beginPath(); octx.arc(p.x * w, p.y * h, 3.2, 0, 7); octx.fill(); }
  }
}

/* ---------------- UI ---------------- */
function setStatus(text, kind) { const s = $("status"); s.textContent = text; s.className = "status " + (kind || ""); }

function renderBars(probs) {
  const order = model.labels.map((l, i) => [l, probs ? probs[i] : 0]);
  const top = probs ? order.reduce((a, b) => (b[1] > a[1] ? b : a))[0] : null;
  $("bars").innerHTML = order.map(([l, p]) => `
    <li class="bar ${l === top ? "is-top" : ""}">
      <span class="name">${moodInfo(l).emoji} ${l}</span>
      <span class="track"><span class="fill" style="width:${(p * 100).toFixed(1)}%"></span></span>
      <span class="pct">${Math.round(p * 100)}%</span>
    </li>`).join("");
}

function setMood(label) {
  if (label === currentMood) return;
  currentMood = label;
  document.body.dataset.mood = label || "idle";
  const m = label ? moodInfo(label) : null;
  $("emoji").textContent = m ? m.emoji : "🎧";
  $("emoji").classList.remove("pop"); void $("emoji").offsetWidth; $("emoji").classList.add("pop");
  $("moodName").textContent = label || "Waiting…";
  $("moodSub").textContent = m ? m.sub : "Start the camera to begin";
  updatePlay();
}

function query() {
  const lang = language === "Other" ? $("otherLang").value.trim() : language;
  const singer = $("singer").value.trim();
  return [lang, currentMood && moodInfo(currentMood).query, "songs", singer].filter(Boolean).join(" ");
}

function updatePlay() {
  const ready = !!currentMood;
  $("playBtn").disabled = !ready;
  $("playText").textContent = ready ? `Play my ${currentMood} playlist` : (running ? "Detecting your mood…" : "Start the camera first");
  $("alt").hidden = !ready;
  if (ready) $("spotifyLink").href = "https://open.spotify.com/search/" + encodeURIComponent(query());
}

function buildChips() {
  $("chips").innerHTML = LANGS.map((l) => `<button type="button" class="chip" aria-pressed="${l === language}" data-lang="${l}">${l}</button>`).join("");
  $("chips").addEventListener("click", (e) => {
    const b = e.target.closest(".chip"); if (!b) return;
    language = b.dataset.lang;
    $("chips").querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", c === b));
    $("otherLang").hidden = language !== "Other";
    if (language === "Other") $("otherLang").focus();
    updatePlay();
  });
  $("singer").addEventListener("input", updatePlay);
  $("otherLang").addEventListener("input", updatePlay);
}

function showPlaceholder(title, text, btn) {
  $("placeholder").hidden = false;
  $("phTitle").textContent = title; $("phText").textContent = text;
  $("startBtn").textContent = btn || "Start camera"; $("startBtn").disabled = false;
}

/* ---------------- camera + loop ---------------- */
async function start() {
  $("startBtn").disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("unsupported");
    setStatus("Requesting camera…", "wait");
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
    video.srcObject = stream; await video.play();

    if (!holistic) {
      setStatus("Loading AI model…", "wait");
      $("phTitle").textContent = "Loading the AI model"; $("phText").textContent = "This takes a few seconds the first time.";
      [model] = await Promise.all([model ? Promise.resolve(model) : loadModel()]);
      holistic = new Holistic({ locateFile: (f) => `mediapipe/${f}` });
      holistic.setOptions({ modelComplexity: 1, smoothLandmarks: true, refineFaceLandmarks: false, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
      holistic.onResults(onResults);
      await holistic.initialize();
    }
    // Crop the frame to 4:3, the same shape as OpenCV's default webcam frame used in training
    const vw = video.videoWidth, vh = video.videoHeight;
    crop.h = vh; crop.w = Math.min(vw, Math.round(vh * 4 / 3));
    if (crop.w === vw) crop.h = Math.min(vh, Math.round(vw * 3 / 4));
    crop.x = Math.round((vw - crop.w) / 2); crop.y = Math.round((vh - crop.h) / 2);
    proc.width = overlay.width = crop.w; proc.height = overlay.height = crop.h;
    $("placeholder").hidden = true; $("live").hidden = false; $("stopBtn").hidden = false;
    running = true; lastFace = performance.now();
    setStatus("Looking for your face…", "wait"); renderBars(null); updatePlay();
    loop();
  } catch (err) {
    console.error(err);
    stop(false);
    if (err.name === "NotAllowedError") showPlaceholder("Camera access was blocked", "Allow camera access in your browser settings, then try again.", "Try again");
    else if (err.name === "NotFoundError") showPlaceholder("No camera found", "Connect a camera and try again.", "Try again");
    else if (err.message === "unsupported") showPlaceholder("Camera not supported", "Please open MoodBeatz in Chrome, Edge or Safari.", "Try again");
    else showPlaceholder("Something went wrong", "Please refresh the page and try again.", "Try again");
    setStatus("Camera off");
  }
}

async function loop() {
  if (!running) return;
  if (!busy && video.readyState >= 2) {
    busy = true;
    pctx.save(); pctx.translate(proc.width, 0); pctx.scale(-1, 1);  // mirror, like cv2.flip(frm, 1)
    pctx.drawImage(video, crop.x, crop.y, crop.w, crop.h, 0, 0, proc.width, proc.height); pctx.restore();
    try { await holistic.send({ image: proc }); } catch (e) { console.error(e); }
    busy = false;
  }
  requestAnimationFrame(loop);
}

function onResults(res) {
  if (!running) return;
  draw(res);
  const now = performance.now();
  if (res.faceLandmarks && res.faceLandmarks.length >= 468) {
    lastFace = now;
    history.push(predict(features(res)));
    if (history.length > SMOOTH_FRAMES) history.shift();
    const avg = model.labels.map((_, i) => history.reduce((s, p) => s + p[i], 0) / history.length);
    renderBars(avg);
    const best = avg.indexOf(Math.max(...avg));
    if (avg[best] >= MIN_CONFIDENCE) setMood(model.labels[best]);
    setStatus("Detecting", "on");
  } else if (now - lastFace > 1200) {
    history = [];
    setStatus("No face detected · move into the frame", "wait");
  }
}

function stop(reset = true) {
  running = false;
  stream?.getTracks().forEach((t) => t.stop()); stream = null;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  $("live").hidden = true; $("stopBtn").hidden = true; history = [];
  if (reset) { setMood(null); renderBars(null); showPlaceholder("Ready when you are", "Your video never leaves your device."); setStatus("Camera off"); }
  updatePlay();
}

/* ---------------- wire up ---------------- */
$("startBtn").addEventListener("click", start);
$("stopBtn").addEventListener("click", () => stop());
$("prefs").addEventListener("submit", (e) => {
  e.preventDefault();
  if (!currentMood) return;
  window.open("https://www.youtube.com/results?search_query=" + encodeURIComponent(query()), "_blank", "noopener");
});
buildChips();
updatePlay();
loadModel().then((m) => { model = m; renderBars(null); });