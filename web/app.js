const $ = id => document.getElementById(id);
let state = {running:false, preview:false};
let busy = false;
let lastError = "";
let eventSignature = "";

function notice(message) {
  $("notice").textContent = message || "";
  $("notice").hidden = !message;
}

async function api(path, options = {}) {
  const response = await fetch(path, {cache:"no-store", ...options});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function updateControls() {
  const locked = busy || state.running;
  for (const id of ["target","file","upload-button","electronics","camera"]) $(id).disabled = locked;
  $("start").disabled = locked || !$("target").value;
  $("stop").disabled = busy || !state.running;
  document.querySelector(".upload").style.opacity = locked ? ".5" : "1";
  document.querySelector(".upload").style.pointerEvents = locked ? "none" : "auto";
  $("run-status").classList.toggle("active", state.running);
  $("run-status").lastElementChild.textContent = state.running
    ? (state.preview ? "Running" : "Starting") : "Stopped";
  $("live-badge").textContent = state.preview ? "LIVE" : state.running ? "STARTING" : "OFFLINE";
  $("live-badge").classList.toggle("live", state.preview);
  $("preview").hidden = !state.preview;
  $("empty-preview").hidden = state.preview;
  $("empty-preview").querySelector("strong").textContent = state.running ? "Starting camera" : "Camera is offline";
  $("empty-preview").querySelector("p").textContent = state.running
    ? "Loading models and opening the camera." : "Start detection to see the live preview.";
}

function showReference() {
  const id = $("target").value;
  $("reference-image").hidden = !id;
  $("ref-placeholder").hidden = !!id;
  if (id) $("reference-image").src = "/api/target-image/" + id;
  updateControls();
}

async function loadTargets(selected) {
  const targets = await api("/api/targets");
  const previous = selected || $("target").value;
  $("target").replaceChildren();
  for (const target of targets) {
    const option = document.createElement("option");
    option.value = target.id;
    option.textContent = target.name;
    $("target").append(option);
  }
  if (targets.some(t => t.id === previous)) $("target").value = previous;
  showReference();
}

async function loadEvents() {
  const events = await api("/api/events");
  const signature = JSON.stringify(events.map(e => e.id));
  if (signature === eventSignature) return;
  eventSignature = signature;
  const list = $("events");
  list.replaceChildren();
  $("event-count").textContent = events.length + (events.length === 1 ? " event" : " events");
  if (!events.length) {
    const empty = document.createElement("p");
    empty.className = "event-empty";
    empty.textContent = "No events yet. Start detection to collect events.";
    list.append(empty);
  }
  for (const event of events) {
    const card = document.createElement("div");
    card.className = "event";
    const image = document.createElement("img");
    image.src = "/api/event-image/" + event.id;
    image.alt = event.label;
    const text = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = event.label;
    const detail = document.createElement("small");
    detail.textContent = new Date(event.timestamp).toLocaleString() +
      " · score " + Number(event.confidence).toFixed(2);
    text.append(title, detail);
    card.append(image, text);
    list.append(card);
  }
}

async function refresh() {
  try {
    state = await api("/api/state");
    updateControls();
    if (state.preview) $("preview").src = "/api/preview?t=" + Date.now();
    if (state.error && state.error !== lastError) {
      lastError = state.error;
      notice("Detector stopped. " + state.error);
    }
    await loadEvents();
  } catch (error) {
    notice("Console connection failed. " + error.message);
  }
}

$("target").addEventListener("change", showReference);
$("upload-button").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", async event => {
  const files = [...event.target.files];
  if (!files.length) return;
  busy = true; updateControls(); notice("");
  let selected;
  try {
    for (const file of files) {
      if (file.size > 8 * 1024 * 1024) throw new Error("Each photo must be 8 MB or smaller.");
      const result = await api("/api/targets?name=" + encodeURIComponent(file.name), {
        method:"POST", body:file
      });
      selected = result.id;
    }
    notice("Reference photo uploaded.");
  } catch (error) {
    notice(error.message);
  } finally {
    await loadTargets(selected).catch(error => notice(error.message));
    event.target.value = "";
    busy = false; updateControls();
  }
});

$("start").addEventListener("click", async () => {
  busy = true; updateControls(); notice(""); lastError = "";
  try {
    await api("/api/start", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({target:$("target").value, camera:Number($("camera").value),
        electronics:$("electronics").checked})});
    await refresh();
  } catch (error) { notice(error.message); }
  finally { busy = false; updateControls(); }
});

$("stop").addEventListener("click", async () => {
  busy = true; updateControls();
  try {
    await api("/api/stop", {method:"POST"});
    $("preview").removeAttribute("src");
    notice("");
    await refresh();
  } catch (error) { notice(error.message); }
  finally { busy = false; updateControls(); }
});

loadTargets().then(refresh).catch(error => notice(error.message));
setInterval(refresh, 1500);
