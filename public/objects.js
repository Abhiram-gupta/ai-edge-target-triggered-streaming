// Keep the COCO TensorFlow runtime in its own document.
let model = null;
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");
window.loadObjectModel = async () => {
  if (!model) model = await cocoSsd.load({
    base:"lite_mobilenet_v2", modelUrl:"/models/coco/model.json"
  });
};
window.detectObjects = async (source,limit,threshold) => {
  canvas.width = source.width;
  canvas.height = source.height;
  context.drawImage(source,0,0);
  return model.detect(canvas,limit,threshold);
};
