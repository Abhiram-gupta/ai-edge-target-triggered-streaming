const $ = id => document.getElementById(id);
const references = [];
const video = $("live-video");
const overlay = $("overlay");
const work = document.createElement("canvas");
const workCtx = work.getContext("2d", {willReadFrequently:true});
let stream = null, running = false, generation = 0, models = null, objects = null;
let descriptor = null, detections = [], samples = [], previousBox = null;
let lastDetection = 0;
let recorder = null, recordCanvas = null, recordingFrame = 0;
let checking = false;
let events = [], savedAt = new Map();

function notice(message = "") {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}
function controls() {
  for (const id of ["target","upload-button","file","electronics","camera"]) $(id).disabled = running;
  $("start").disabled = running || checking || !$("target").value;
  $("check-models").disabled = running || checking;
  $("stop").disabled = !running;
  $("record").disabled = !running || !video.videoWidth || !window.MediaRecorder ||
    !HTMLCanvasElement.prototype.captureStream;
  $("record").textContent = recorder ? "Stop recording" : "Record preview";
  $("run-status").classList.toggle("active", running);
  $("run-status").lastElementChild.textContent = running ? "Running" : "Stopped";
  $("live-badge").textContent = running ? "LIVE" : "OFFLINE";
  $("live-badge").classList.toggle("live", running);
  video.hidden = overlay.hidden = !running;
  $("empty-preview").hidden = running;
}
function referencePreview() {
  const ref = references.find(r => r.id === $("target").value);
  $("reference-image").hidden = !ref;
  $("ref-placeholder").toggleAttribute("hidden", !!ref);
  if (ref) $("reference-image").src = ref.url;
  controls();
}
function overlap(a,b) {
  const x = Math.max(0,Math.min(a.x+a.width,b.x+b.width)-Math.max(a.x,b.x));
  const y = Math.max(0,Math.min(a.y+a.height,b.y+b.height)-Math.max(a.y,b.y));
  const i = x*y;
  return i / Math.max(1,a.width*a.height+b.width*b.height-i);
}
function loadModels() {
  if (!models) {
    models = Promise.all([
      faceapi.nets.tinyFaceDetector.loadFromUri("/models"),
      faceapi.nets.faceLandmark68TinyNet.loadFromUri("/models"),
      faceapi.nets.faceRecognitionNet.loadFromUri("/models")
    ]).catch(error => { models = null; throw error; });
  }
  return models;
}
function loadObjects() {
  if (!objects) objects = new Promise((resolve,reject) => {
    const frame = document.createElement("iframe");
    frame.hidden = true;
    frame.src = "/objects.html";
    frame.onload = async () => {
      try {
        await frame.contentWindow.loadObjectModel();
        resolve({detect:(canvas,limit,threshold) =>
          frame.contentWindow.detectObjects(canvas,limit,threshold)});
      } catch (error) { frame.remove(); reject(error); }
    };
    frame.onerror = () => { frame.remove(); reject(new Error("Could not load electronics model.")); };
    document.body.append(frame);
  }).catch(error => { objects = null; throw error; });
  return objects;
}
const options = () => new faceapi.TinyFaceDetectorOptions({inputSize:320,scoreThreshold:0.5});
async function getDescriptor(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  const faces = await faceapi.detectAllFaces(image,options()).withFaceLandmarks(true).withFaceDescriptors();
  if (faces.length !== 1) throw new Error("Choose a reference photo with exactly one clear face.");
  return faces[0].descriptor;
}
function saveEvent(label, score, box) {
  const now = performance.now();
  if (now - (savedAt.get(label) ?? -Infinity) < 5000) return;
  savedAt.set(label,now);
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1,Math.round(box.width));
  canvas.height = Math.max(1,Math.round(box.height));
  canvas.getContext("2d").drawImage(work,box.x,box.y,box.width,box.height,0,0,canvas.width,canvas.height);
  events.unshift({label,score,time:new Date(),image:canvas.toDataURL("image/jpeg",0.75)});
  events = events.slice(0,50);
  renderEvents();
}
function renderEvents() {
  const list = $("events");
  list.replaceChildren();
  $("event-count").textContent = events.length + (events.length === 1 ? " event" : " events");
  if (!events.length) {
    const p = document.createElement("p");
    p.className = "event-empty"; p.textContent = "No events yet. Start detection to collect events.";
    list.append(p);
  }
  for (const event of events) {
    const card = document.createElement("div"); card.className = "event";
    const image = document.createElement("img"); image.src = event.image; image.alt = event.label;
    const text = document.createElement("div");
    const title = document.createElement("strong"); title.textContent = event.label;
    const detail = document.createElement("small");
    detail.textContent = event.time.toLocaleString() + " · score " + event.score.toFixed(2);
    text.append(title,detail); card.append(image,text); list.append(card);
  }
}
function paint() {
  if (!running) return;
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0,0,overlay.width,overlay.height);
  for (const d of performance.now() - lastDetection < 1500 ? detections : []) {
    ctx.strokeStyle = d.target ? "#42d5bd" : "#ffca70";
    ctx.fillStyle = ctx.strokeStyle; ctx.lineWidth = 2; ctx.font = "16px system-ui";
    ctx.strokeRect(d.box.x,d.box.y,d.box.width,d.box.height);
    ctx.fillText(d.label,d.box.x,Math.max(18,d.box.y-4));
  }
  requestAnimationFrame(paint);
}
async function infer(id, objectModel) {
  while (running && id === generation) {
    const started = performance.now();
    if (video.readyState >= 2) {
      const width = Math.min(640,video.videoWidth);
      const height = Math.round(width * video.videoHeight / video.videoWidth);
      if (work.width !== width || work.height !== height) {
        work.width = overlay.width = width;
        work.height = overlay.height = height;
      }
      workCtx.drawImage(video,0,0,width,height);
      const faces = await faceapi.detectAllFaces(work,options()).withFaceLandmarks(true).withFaceDescriptors();
      if (!running || id !== generation) return;
      const matches = faces.map(f => ({
        box:f.detection.box, distance:faceapi.euclideanDistance(descriptor,f.descriptor)
      })).filter(f => f.distance < 0.5);
      const next = [];
      if (matches.length === 1) {
        const match = matches[0];
        if (previousBox && overlap(previousBox,match.box) < 0.25) samples = [];
        previousBox = match.box;
        samples.push(true); samples = samples.slice(-3);
        if (samples.length === 3) {
          next.push({box:match.box,label:"Target",target:true});
          saveEvent("target",1-match.distance,match.box);
        }
      } else { samples = []; previousBox = null; }
      if (objectModel) {
        const predictions = await objectModel.detect(work,20,0.5);
        if (!running || id !== generation) return;
        const allowed = new Set(["cell phone","laptop","tv","keyboard","mouse","remote"]);
        for (const p of predictions.filter(p => allowed.has(p.class))) {
          const [x,y,width,height] = p.bbox;
          const box = {x,y,width,height};
          next.push({box,label:p.class,target:false});
          saveEvent(p.class,p.score,box);
        }
      }
      detections = next;
      lastDetection = performance.now();
    }
    await new Promise(resolve => setTimeout(resolve,Math.max(100,250-(performance.now()-started))));
  }
}
async function cameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
  const selected = $("camera").value;
  $("camera").replaceChildren(new Option("Default camera",""));
  for (const [i,device] of devices.entries()) $("camera").add(new Option(device.label || "Camera " + (i+1),device.deviceId));
  if ([...$("camera").options].some(o => o.value === selected)) $("camera").value = selected;
}
function stop() {
  running = false; generation++;
  if (recorder && recorder.state !== "inactive") recorder.stop();
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null; video.srcObject = null; detections = []; samples = []; previousBox = null;
  controls();
}
$("upload-button").onclick = () => $("file").click();
$("file").onchange = () => {
  for (const file of $("file").files) {
    if (file.size > 8*1024*1024 || !file.type.startsWith("image/")) {
      notice("Choose an image up to 8 MB."); continue;
    }
    const id = String(references.length);
    references.push({id,url:URL.createObjectURL(file)});
    $("target").add(new Option(file.name,id));
    $("target").value = id;
  }
  $("file").value = ""; referencePreview();
};
$("target").onchange = referencePreview;
$("check-models").onclick = async () => {
  checking = true; controls(); notice("Checking browser models…");
  try {
    await loadModels(); const model = await loadObjects();
    const test = document.createElement("canvas");
    test.width = 320; test.height = 240;
    test.getContext("2d").fillRect(0,0,320,240);
    await faceapi.detectAllFaces(test,options()).withFaceLandmarks(true).withFaceDescriptors();
    await model.detect(test,1,0.5);
    notice("Face and electronics models are ready.");
  } catch (error) { notice("Model check failed. " + error.message); }
  finally { checking = false; controls(); }
};
$("start").onclick = async () => {
  notice("Loading models and requesting camera access…");
  running = true; const id = ++generation; controls();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera access requires HTTPS or localhost.");
    const deviceId = $("camera").value;
    stream = await navigator.mediaDevices.getUserMedia({audio:false,video:{
      width:{ideal:640},height:{ideal:480},frameRate:{ideal:30},
      ...(deviceId ? {deviceId:{exact:deviceId}} : {})
    }});
    if (!running || id !== generation) { stream.getTracks().forEach(t=>t.stop()); return; }
    video.srcObject = stream; await video.play();
    cameras().catch(()=>{});
    const electronics = $("electronics").checked;
    await loadModels();
    const objectModel = electronics ? await loadObjects() : null;
    const ref = references.find(r => r.id === $("target").value);
    descriptor = await getDescriptor(ref.url);
    if (!running || id !== generation) return;
    notice(""); controls(); requestAnimationFrame(paint);
    infer(id,objectModel).catch(error => { stop(); notice(error.message); });
  } catch (error) { stop(); notice(error.message); }
};
$("stop").onclick = () => { stop(); notice(""); };
$("record").onclick = () => {
  if (recorder) { if (recorder.state !== "inactive") recorder.stop(); return; }
  try {
    recordCanvas = document.createElement("canvas");
    recordCanvas.width = video.videoWidth; recordCanvas.height = video.videoHeight;
    const ctx = recordCanvas.getContext("2d");
    const output = recordCanvas.captureStream(30);
    const chunks = [];
    recorder = new MediaRecorder(output);
    recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    recorder.onstop = () => {
      cancelAnimationFrame(recordingFrame);
      output.getTracks().forEach(t=>t.stop());
      const blob = new Blob(chunks,{type:recorder.mimeType || "video/webm"});
      const url = URL.createObjectURL(blob), link = document.createElement("a");
      link.href = url; link.download = "edge-preview." + (blob.type.includes("mp4") ? "mp4" : "webm");
      link.click(); setTimeout(()=>URL.revokeObjectURL(url),10000);
      recorder = null; controls();
    };
    const render = () => {
      if (!recorder || recorder.state === "inactive") return;
      ctx.drawImage(video,0,0,recordCanvas.width,recordCanvas.height);
      ctx.drawImage(overlay,0,0,recordCanvas.width,recordCanvas.height);
      recordingFrame = requestAnimationFrame(render);
    };
    recorder.start(1000); render(); controls();
  } catch (error) { recorder = null; notice(error.message); }
};
renderEvents(); controls();
