"""ab_test.py's trials as a page's HTML fragment (fill the html-doc template with it): each trial
plays the two clips as A and B in an order drawn in the browser, asks which is the original, and
tells nothing until the end.

usage: ab_page.py TRIALS_JSON OUT_HTML OTHER_NAME"""
import base64
import html
import json
import sys

trials = json.load(open(sys.argv[1]))
other = sys.argv[3]
# Which file is which, kept out of plain sight in the page source.
key = base64.b64encode(json.dumps([[t["original"], t["distilled"]] for t in trials]).encode()).decode()
parts = [f"""
<style>
.trial {{ border: 1px solid var(--border); border-radius: 8px; padding: 0.8em 1em; margin: 1.2em 0; }}
.trial .meta {{ color: var(--muted); font-size: 0.9em; }}
.trial .text {{ margin: 0.3em 0 0.7em; }}
.pair {{ display: grid; grid-template-columns: max-content 1fr; gap: 0.4em 1em; align-items: center; }}
.pair audio {{ width: 100%; min-width: 0; height: 2.2em; }}
.choice {{ display: flex; gap: 0.6em; margin-top: 0.7em; flex-wrap: wrap; align-items: center; }}
.choice button {{ padding: 0.35em 0.9em; }}
.choice button.picked {{ outline: 3px solid var(--accent, #4a7); font-weight: 600; }}
.trial.done {{ opacity: 0.75; }}
#bar {{ position: sticky; top: 0; background: var(--bg, #fff); padding: 0.5em 0; z-index: 2; border-bottom: 1px solid var(--border); }}
#result table {{ margin-top: 0.6em; }}
</style>
<p>{len(trials)} held-out passages, each read by the original Kokoro-82M and by {html.escape(other)}, from the same
phonemes, voice and noise seed. In each trial the two are labelled A and B in a random order, drawn fresh in your
browser. Pick the one you think is the original; guess when you can't tell, since a forced guess is what makes the
count meaningful. Nothing is revealed until you press "Show results". The second clip of each pair is scaled to
the first's overall loudness, so volume isn't a clue. Timing and pitch can differ slightly, because each model
runs on its own. Your answers are kept in this browser, so reloading doesn't lose them or reshuffle.</p>
<div id="bar"><span id="progress"></span> <button id="show">Show results</button> <button id="reset">Start over (reshuffle)</button></div>
<div id="result"></div>
"""]
for i, t in enumerate(trials):
    parts.append(f"""
<div class="trial" data-i="{i}">
<div class="meta">Trial {i + 1} · voice {html.escape(t["voice"])}</div>
<div class="text">{html.escape(t["text"])}</div>
<div class="pair"><span>A</span><audio controls preload="none" data-slot="0"></audio>
<span>B</span><audio controls preload="none" data-slot="1"></audio></div>
<div class="choice">Which is the original? <button data-pick="0">A</button><button data-pick="1">B</button></div>
</div>""")
parts.append("<script>const KEY = " + json.dumps(key) + "; const OTHER = " + json.dumps(other) + ";</script>")
parts.append("""
<script>
const files = JSON.parse(atob(KEY));
const STORE = "ab:" + KEY.slice(0, 24);
let state = JSON.parse(localStorage.getItem(STORE) || "null");
function fresh() {
  state = {order: files.map(() => Math.random() < 0.5 ? 0 : 1), picks: files.map(() => null)};
  localStorage.setItem(STORE, JSON.stringify(state));
}
if (!state || state.order.length !== files.length) fresh();
// order[i] is the slot (0 = A, 1 = B) that holds the original
function draw() {
  for (const el of document.querySelectorAll(".trial")) {
    const i = +el.dataset.i;
    for (const a of el.querySelectorAll("audio")) {
      const src = files[i][+a.dataset.slot === state.order[i] ? 0 : 1];
      if (a.getAttribute("src") !== src) a.src = src;
    }
    for (const b of el.querySelectorAll("[data-pick]")) b.classList.toggle("picked", state.picks[i] === +b.dataset.pick);
    el.classList.toggle("done", state.picks[i] !== null);
  }
  const n = state.picks.filter(p => p !== null).length;
  document.getElementById("progress").textContent = `${n} of ${files.length} answered.`;
}
function tail(k, n) {  // chance of k or more right out of n by guessing
  let p = 0, c = 1;
  for (let j = 0; j <= n; j++) { if (j >= k) p += c; c = c * (n - j) / (j + 1); }
  return p / 2 ** n;
}
document.addEventListener("click", e => {
  const b = e.target.closest("[data-pick]");
  if (!b) return;
  state.picks[+b.closest(".trial").dataset.i] = +b.dataset.pick;
  localStorage.setItem(STORE, JSON.stringify(state));
  document.getElementById("result").textContent = "";
  draw();
});
document.getElementById("reset").addEventListener("click", () => {
  if (confirm("Clear your answers and reshuffle A and B?")) { fresh(); document.getElementById("result").textContent = ""; draw(); }
});
document.getElementById("show").addEventListener("click", () => {
  const done = state.picks.map((p, i) => [p, i]).filter(([p]) => p !== null);
  const right = done.filter(([p, i]) => p === state.order[i]).length;
  const n = done.length;
  const out = document.getElementById("result");
  if (!n) { out.textContent = "No answers yet."; return; }
  const p = tail(right, n);
  let verdict = p < 0.05 ? "That is unlikely to be guessing: you can tell them apart."
    : tail(n - right, n) < 0.05 ? "You picked the other model as the original more often than guessing would: you can tell them apart, and prefer " + OTHER + "."
    : "That is consistent with guessing.";
  let rows = done.map(([pick, i]) => `<tr><td>${i + 1}</td><td>${"AB"[pick]}</td><td>${"AB"[state.order[i]]}</td><td>${pick === state.order[i] ? "right" : "wrong"}</td></tr>`).join("");
  out.innerHTML = `<p><strong>${right} of ${n} right.</strong> Guessing would get ${right} or more right ${(100 * p).toFixed(1)}% of the time. ${verdict}</p>` +
    `<details><summary>Each trial</summary><table><thead><tr><th>Trial</th><th>Your pick</th><th>The original was</th><th></th></tr></thead><tbody>${rows}</tbody></table></details>`;
});
draw();
</script>
""")
open(sys.argv[2], "w").write("".join(parts))
