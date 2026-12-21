const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

test("startup runs both models and recording downloads", async () => {
  let context, passes = 0, downloads = 0, stopped = false;
  class Canvas {
    constructor() { this.width = 300; this.height = 150; }
    getContext() { return {drawImage(){}, clearRect(){}, strokeRect(){}, fillText(){}}; }
    toDataURL() { return "data:image/jpeg;base64,AA=="; }
    captureStream() { return {getTracks:()=>[{stop(){}}]}; }
  }
  class Element {
    constructor() {
      this.value = ""; this.checked = true; this.options = [];
      this.classList = {toggle(){}};
      this.lastElementChild = {textContent:""};
    }
    append() {} replaceChildren() {} toggleAttribute() {} add() {}
    click() { if (this.download) downloads++; }
  }
  const elements = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id,new Element());
    return elements.get(id);
  };
  Object.assign(element("live-video"), {
    readyState:2, videoWidth:640, videoHeight:480, play:async()=>{}
  });
  const document = {
    getElementById:element,
    createElement(tag) {
      if (tag === "canvas") return new Canvas();
      if (tag === "iframe") return {
        contentWindow:{
          loadObjectModel:async()=>{},
          detectObjects:async()=>{ passes++; return [{class:"cell phone",score:0.9,bbox:[1,2,20,20]}]; }
        }, remove(){}
      };
      return new Element();
    },
    body:{append(frame){ queueMicrotask(()=>frame.onload()); }}
  };
  const face = {detection:{box:{x:10,y:10,width:30,height:30}},descriptor:[1]};
  const faceapi = {
    nets:Object.fromEntries(["tinyFaceDetector","faceLandmark68TinyNet","faceRecognitionNet"]
      .map(name=>[name,{loadFromUri:async()=>{}}])),
    TinyFaceDetectorOptions:class {},
    detectAllFaces:()=>({withFaceLandmarks:()=>({withFaceDescriptors:async()=>[face]})}),
    euclideanDistance:()=>0.2
  };
  class Recorder {
    constructor() { this.state = "inactive"; this.mimeType = "video/webm"; }
    start() { this.state = "recording"; }
    stop() { this.state = "inactive"; this.onstop(); }
  }
  context = vm.createContext({
    document, faceapi, HTMLCanvasElement:Canvas, MediaRecorder:Recorder, Blob,
    Image:class { async decode() {} },
    navigator:{mediaDevices:{
      getUserMedia:async()=>({getTracks:()=>[{stop(){ stopped = true; }}]}),
      enumerateDevices:async()=>[]
    }},
    URL:{createObjectURL:()=>"blob:test",revokeObjectURL(){}},
    performance:{now:()=>10000},
    requestAnimationFrame:()=>1, cancelAnimationFrame(){},
    setTimeout(fn,delay) {
      if (delay < 1000) queueMicrotask(()=>{
        if (passes >= 3) vm.runInContext("running = false",context);
        fn();
      });
    },
    queueMicrotask
  });
  context.window = context;
  vm.runInContext(fs.readFileSync("public/app.js","utf8"),context);
  vm.runInContext('references.push({id:"0",url:"blob:reference"}); $("target").value="0"',context);
  await element("start").onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(passes,3);
  const labels = JSON.parse(vm.runInContext("JSON.stringify(events.map(e=>e.label))",context));
  assert.ok(labels.includes("target"));
  assert.ok(labels.includes("cell phone"));
  vm.runInContext("running = true",context);
  element("record").onclick();
  element("record").onclick();
  assert.equal(downloads,1);
  element("stop").onclick();
  assert.equal(stopped,true);
});
