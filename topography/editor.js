"use strict";
const el = id => document.getElementById(id);
const map = el("map");
const colors = {
  ocean: ["#bce3d9", "#77b9bc", "#428b9f", "#2e657f", "#203f60"],
  land:  ["#b6c594", "#9da777", "#bca378", "#b89270", "#eee1c5"],
};
const views = {
  bathymetry: {title: "Ocean depth", ticks: [0, 1500, 3000, 4500, 6000], palette: colors.ocean},
  topography: {title: "Land height", ticks: [0, 1000, 2000, 3000, 4000], palette: colors.land},
  relief: {title: "Surface elevation", ticks: [-6000, -3000, 0, 2000, 4000],
           palette: [colors.ocean[4], colors.ocean[2], colors.land[0], colors.land[2], colors.land[4]]},
};
function shade(a, b, t) {
  const rgb = [1, 3, 5].map(i => {
    const lo = parseInt(a.slice(i, i + 2), 16), hi = parseInt(b.slice(i, i + 2), 16);
    return Math.round(lo + t * (hi - lo));
  });
  return "rgb(" + rgb.join(",") + ")";
}
const fmt = new Intl.NumberFormat(undefined, {maximumFractionDigits: 2});
let data, paths = [], currentView = "relief", tool = "raise", pan = false;
let selected = null, hovered = null, hold = null, drag = null, repeat = null;
let zoom = 1, center, homeWidth, homeHeight, busy = false, savedSignature = "[]";
const edits = new Map(), undo = [], redo = [], savedFiles = new Map();
const signature = () => JSON.stringify([...edits].sort((a,b) => a[0] - b[0]));
const elevation = id => edits.get(id) ?? data.elevation[id];

function wet(id) {
  return edits.has(id) ? elevation(id) < 0 : !data.land[id];
}
function depth(id) {
  return edits.has(id) ? Math.max(data.floor, -elevation(id)) : data.depth[id];
}
function paint(id) {
  const water = wet(id), h = elevation(id), spec = views[currentView];
  let fill;
  if (currentView === "bathymetry" && !water) fill = "#c5c8c1";
  else if (currentView === "topography" && water) fill = "#86b4c6";
  else {
    const v = water ? (currentView === "bathymetry" ? depth(id) : -depth(id)) : h;
    const k = spec.ticks;
    let j = 0;
    while (j < k.length - 2 && v > k[j + 1]) j++;
    const t = Math.max(0, Math.min(1, (v - k[j]) / (k[j + 1] - k[j])));
    const next = currentView === "relief" && water && j === 1 ? colors.ocean[0] : spec.palette[j+1];
    fill = shade(spec.palette[j], next, t);
  }
  paths[id].setAttribute("fill", fill);
  paths[id].classList.toggle("edited", edits.has(id));
}

function legend() {
  const v = views[currentView];
  el("legend-title").textContent = v.title;
  const stops = v.palette.map((color,i) => color + " " + i*25 + "%");
  if (currentView === "relief") stops.splice(2, 0, colors.ocean[0] + " 50%");
  el("ramp").style.background = "linear-gradient(to right, " + stops.join(",") + ")";
  el("ticks").replaceChildren(...v.ticks.map(value => {
    const span = document.createElement("span"); span.textContent = fmt.format(value); return span;
  }));
}

function inspect() {
  const id = hovered ?? selected;
  if (id === null) { el("inspect").textContent = "Point at a cell to inspect it."; return; }
  const land = !wet(id), h = elevation(id);
  const measure = land ? "Land height " + fmt.format(h) + " m" : "Ocean depth " + fmt.format(depth(id)) + " m";
  const raw = !land && -h !== depth(id) ? " · before floor " + fmt.format(-h) + " m" : "";
  const lat = data.lat[id], lon = data.lon[id];
  el("inspect").textContent = "Cell " + id + " · " + Math.abs(lat).toFixed(2) + "°" + (lat < 0 ? "S" : "N") +
    ", " + Math.abs(lon).toFixed(2) + "°" + (lon < 0 ? "W" : "E") + "\n" + measure + raw;
}
function select(id) {
  if (selected !== null) paths[selected].classList.remove("focused");
  selected = id;
  if (id !== null) { paths[id].classList.add("focused"); el("cell-id").value = id; }
  el("apply").disabled = id === null;
  inspect();
}
function status(message, error = false) {
  el("status").textContent = message;
  el("status").classList.toggle("error", error);
}
function controls() {
  el("undo").disabled = !undo.length; el("redo").disabled = !redo.length;
  el("changed").textContent = edits.size + (edits.size === 1 ? " cell" : " cells") +
    " edited" + (signature() === savedSignature ? "" : " · Unsaved");
  el("save").disabled = busy || !data;
}
function setElevation(id, value) {
  if (value === data.elevation[id]) edits.delete(id); else edits.set(id, value);
  paint(id); inspect(); controls();
}
function brush(id) {
  const amount = el("amount").valueAsNumber;
  if (!Number.isFinite(amount) || (tool !== "set" && amount <= 0)) {
    status(tool === "set" ? "Enter a finite elevation." : "Enter a positive increment.", true);
    return false;
  }
  const value = tool === "set" ? amount : elevation(id) + (tool === "raise" ? amount : -amount);
  if (!Number.isFinite(value)) { status("Elevation is outside the numeric range.", true); return false; }
  setElevation(id, value);
  return true;
}
function remember(id, before) {
  const after = elevation(id);
  if (after !== before) { undo.push({id, before, after}); redo.length = 0; }
  controls();
}
function endGesture() {
  clearTimeout(repeat); repeat = null;
  if (hold) remember(hold.id, hold.before);
  hold = null; drag = null; map.classList.remove("panning");
}
function historyStep(from, to, key) {
  endGesture();
  const entry = from.pop();
  if (!entry) return;
  to.push(entry); hovered = null; select(entry.id); setElevation(entry.id, entry[key]);
}
function useTool(next) {
  endGesture(); tool = next; setPan(false);
  for (const b of document.querySelectorAll("[data-tool]")) b.setAttribute("aria-pressed", b.dataset.tool === tool);
  el("amount-label").textContent = tool === "set" ? "Signed elevation" : "Increment";
  if (tool === "set") el("amount").removeAttribute("min");
  else el("amount").min = "0";
  el("brush-hint").textContent = tool === "set" ? "Negative values set ocean depth. Zero sets land." : "Click a cell once, or hold to repeat.";
}
function setPan(value) {
  pan = value; el("pan").setAttribute("aria-pressed", pan); map.classList.toggle("pan", pan);
}
function viewBox() {
  const w = homeWidth / zoom, h = homeHeight / zoom;
  center.x = Math.max(w/2 - (homeWidth-1000)/2, Math.min(1000 + (homeWidth-1000)/2 - w/2, center.x));
  center.y = Math.max(h/2 - (homeHeight-data.mapHeight)/2, Math.min(data.mapHeight + (homeHeight-data.mapHeight)/2 - h/2, center.y));
  map.setAttribute("viewBox", [center.x-w/2, center.y-h/2, w, h].join(" "));
}
function point(e) {
  return new DOMPoint(e.clientX, e.clientY).matrixTransform(map.getScreenCTM().inverse());
}
function magnify(factor, at = center) {
  const old = zoom;
  zoom = Math.max(1, Math.min(32, zoom*factor));
  center = {x:at.x+(center.x-at.x)*old/zoom, y:at.y+(center.y-at.y)*old/zoom};
  viewBox();
}
function fit() {
  zoom = 1; homeWidth = 1030; homeHeight = data.mapHeight + 36;
  center = {x:500, y:data.mapHeight/2}; viewBox();
}

map.addEventListener("pointerdown", e => {
  if (!data || !e.isPrimary || (e.button !== 0 && e.button !== 1)) return;
  if (pan || e.button === 1) {
    const ctm = map.getScreenCTM();
    drag = {x:e.clientX, y:e.clientY, cx:center.x, cy:center.y, scale:ctm.a};
    map.classList.add("panning");
  } else {
    if (!e.target.hasAttribute("data-cell")) return;
    const id = Number(e.target.dataset.cell); select(id);
    hold = {id, before:elevation(id)};
    if (!brush(id)) { endGesture(); return; }
    if (tool !== "set") {
      const tick = () => { if (hold && brush(id)) repeat = setTimeout(tick, 120); };
      repeat = setTimeout(tick, 420);
    }
  }
  e.preventDefault(); map.setPointerCapture(e.pointerId);
});
map.addEventListener("pointermove", e => {
  if (drag) {
    center = {x:drag.cx-(e.clientX-drag.x)/drag.scale, y:drag.cy-(e.clientY-drag.y)/drag.scale}; viewBox();
  } else if (!hold && data) {
    hovered = e.target.hasAttribute("data-cell") ? Number(e.target.dataset.cell) : null; inspect();
  }
});
map.addEventListener("pointerleave", () => { hovered = null; if (data) inspect(); });
for (const type of ["pointerup","pointercancel","lostpointercapture"]) map.addEventListener(type, endGesture);
window.addEventListener("blur", endGesture);
document.addEventListener("visibilitychange", () => { if (document.hidden) endGesture(); });
map.addEventListener("wheel", e => {
  if (!data) return;
  e.preventDefault(); magnify(Math.exp(-Math.max(-100, Math.min(100, e.deltaY))*.007), point(e));
}, {passive:false});
el("zoom-in").onclick = () => { if (data) magnify(1.5); };
el("zoom-out").onclick = () => { if (data) magnify(1/1.5); };
el("fit").onclick = () => { if (data) fit(); };
el("pan").onclick = () => setPan(!pan);
el("view").onchange = e => { currentView = e.target.value; if (data) { paths.forEach((_,i)=>paint(i)); legend(); } };
for (const b of document.querySelectorAll("[data-tool]")) b.onclick = () => useTool(b.dataset.tool);
el("undo").onclick = () => historyStep(undo,redo,"before");
el("redo").onclick = () => historyStep(redo,undo,"after");
el("cell-id").oninput = e => {
  if (!data) return;
  hovered = null;
  const id = e.target.valueAsNumber;
  select(Number.isInteger(id) && id >= 0 && id < paths.length ? id : null);
};
el("apply").onclick = () => {
  if (selected === null) return;
  const before = elevation(selected);
  if (brush(selected)) remember(selected, before);
};
window.addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !["INPUT","SELECT"].includes(e.target.tagName)) {
    e.preventDefault(); (e.shiftKey ? el("redo") : el("undo")).click();
  }
});
window.addEventListener("beforeunload", e => {
  if (signature() !== savedSignature) { e.preventDefault(); e.returnValue = ""; }
});
el("save").onclick = async () => {
  if (busy || !data) return;
  endGesture();
  const filename = el("filename").value.trim(), saving = signature();
  busy = true; controls(); status("Saving…");
  try {
    const response = await fetch("/save", {method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({filename, edits:Object.fromEntries(edits), previous:savedFiles.get(filename) ?? null})});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Save failed");
    savedFiles.set(filename, result.version); savedSignature = saving; status("Saved " + filename);
  } catch (error) { status(error.message, true); }
  finally { busy = false; controls(); }
};

async function start() {
  const response = await fetch("/geography");
  if (!response.ok) throw new Error("Could not load the geography");
  data = await response.json();
  const group = el("polygons"), fragment = document.createDocumentFragment();
  paths = data.paths.map((d,id) => {
    const p = document.createElementNS("http://www.w3.org/2000/svg","path");
    p.setAttribute("d",d); p.dataset.cell = id; fragment.append(p); return p;
  });
  delete data.paths;
  paths.forEach((_,i)=>paint(i)); group.append(fragment);
  el("source").textContent = data.source; el("mesh-name").textContent = data.mesh;
  el("filename").value = data.filename; el("destination").textContent = data.outputDir;
  el("cell-id").max = paths.length-1;
  el("projection").textContent = "Robinson · " + fmt.format(paths.length) + " cells";
  legend(); fit(); controls();
}
start().catch(error => { status(error.message, true); el("changed").textContent = "Loading failed"; });
