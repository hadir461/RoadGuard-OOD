// Palette, geometry and procedural defects from the supplied Hero animé.html.
// These illustrative counters/confidences never read predictions or call the API.
export const ROAD_CLASSES = [
  ["D00", "#4d8bff"], ["D10", "#3ee0c5"], ["D20", "#ffd23f"], ["D40", "#ff6b6b"],
];
const BOX_WIDTH = [.18, 1.05, .9, .85];
const BOX_HEIGHT = [1.1, .25, .9, .65];

export function createRoadHero(canvas, { onCounts = () => {} } = {}) {
  const cx = canvas.getContext("2d");
  // Canvas can be unavailable in non-graphical environments.
  if (typeof cx?.setTransform !== "function") return { setPaused() {}, destroy() {} };
  let width, height, horizon, vanishingX, halfWidth, mountains = [];
  let offset = 0, objects = [], nextSpawn = 0, last = null, elapsed = 0;
  let paused = false, destroyed = false, request = null;
  const found = [0, 0, 0, 0];
  const project = (z, u) => [vanishingX + u * (z * halfWidth + 3), horizon + (height - horizon) * z];
  function polygon(points) {
    cx.beginPath();
    points.forEach((p, i) => i ? cx.lineTo(...p) : cx.moveTo(...p));
    cx.closePath(); cx.fill();
  }
  function shape(type) {
    if (type === 0) return [[0, -1], [.1, -.6], [-.1, -.2], [.08, .2], [-.05, .6], [0, 1]];
    if (type === 1) return [[-1, 0], [-.5, .15], [0, -.1], [.5, .1], [1, 0]];
    if (type !== 2) return [];
    return Array.from({ length: 8 }, (_, i) => {
      const angle = i * .8 + Math.random() * .4;
      return [Math.cos(angle) * (.5 + Math.random() * .4), Math.sin(angle) * (.5 + Math.random() * .4)];
    });
  }
  function drawObject(object, z) {
    const point = project(z, object.u), scale = z * 74;
    cx.save(); cx.translate(...point); cx.scale(scale, scale * .5);
    cx.lineJoin = cx.lineCap = "round";
    if (object.type === 3) {
      cx.fillStyle = "#06090c"; cx.beginPath(); cx.ellipse(0, 0, .8, .6, .3, 0, 6.3); cx.fill();
      cx.strokeStyle = "rgba(255,255,255,.2)"; cx.lineWidth = 2 / scale; cx.stroke();
    } else {
      cx.strokeStyle = "#06090c"; cx.lineWidth = (object.type === 2 ? 1.6 : 2.6) / scale; cx.beginPath();
      object.points.forEach((p, i) => {
        if (object.type === 2) {
          cx.moveTo(0, 0); cx.lineTo(...p);
          if (i) cx.lineTo(...object.points[i - 1]);
        } else if (i) cx.lineTo(...p);
        else cx.moveTo(...p);
      });
      cx.stroke();
    }
    cx.restore();
  }
  function drawBox(object, z) {
    const point = project(z, object.u), scale = z * 74;
    const pulse = 1 + Math.max(0, 1 - (elapsed - object.detectedAt) / 300) * .5;
    const w = BOX_WIDTH[object.type] * scale * pulse + 7;
    const h = BOX_HEIGHT[object.type] * scale * .5 * pulse + 7;
    const x = point[0] - w, y = point[1] - h, corner = Math.min(13, w * .6);
    const [name, color] = ROAD_CLASSES[object.type];
    cx.strokeStyle = color; cx.lineWidth = 2.5; cx.beginPath();
    [[x, y, 1, 1], [x + 2 * w, y, -1, 1], [x, y + 2 * h, 1, -1], [x + 2 * w, y + 2 * h, -1, -1]].forEach((c) => {
      cx.moveTo(c[0], c[1] + c[3] * corner); cx.lineTo(c[0], c[1]); cx.lineTo(c[0] + c[2] * corner, c[1]);
    });
    cx.stroke();
    const text = `${name} ${object.confidence.toFixed(2).replace(".", ",")}`;
    cx.font = '700 11.5px "Plus Jakarta Sans", "Segoe UI", sans-serif';
    cx.fillStyle = color; cx.fillRect(x, y - 18, cx.measureText(text).width + 10, 16);
    cx.fillStyle = "#06090c"; cx.fillText(text, x + 5, y - 6);
  }
  function gradient(y1, y2, from, to) {
    const result = cx.createLinearGradient(0, y1, 0, y2);
    result.addColorStop(0, from); result.addColorStop(1, to);
    return result;
  }
  function draw() {
    if (!width || !height) return;
    cx.fillStyle = gradient(0, horizon, "#203b3e", "#99c8b5"); cx.fillRect(0, 0, width, horizon + 1);
    cx.fillStyle = "rgba(67,102,103,.65)"; cx.beginPath(); cx.moveTo(0, horizon);
    mountains.forEach(([x, y]) => cx.lineTo(x, horizon - y)); cx.lineTo(width, horizon); cx.fill();
    cx.fillStyle = gradient(horizon, height, "#39554e", "#172b2c"); cx.fillRect(0, horizon, width, height - horizon);
    cx.fillStyle = gradient(horizon, height, "#485451", "#1a2527");
    polygon([project(0, -1), project(0, 1), project(1, 1), project(1, -1)]);
    cx.fillStyle = "rgba(255,248,233,.92)";
    polygon([project(0, -.95), project(0, -.9), project(1, -.9), project(1, -.95)]);
    polygon([project(0, .9), project(0, .95), project(1, .95), project(1, .9)]);
    cx.fillStyle = "#e8c88c";
    for (let k = 0; k < 18; k++) {
      const w = ((k * .55 - offset) % 9.9 + 9.9) % 9.9 + 1, z1 = 1 / w, z2 = 1 / (w + .22);
      polygon([project(z1, -.018), project(z1, .018), project(z2, .018), project(z2, -.018)]);
    }
    for (let i = objects.length - 1; i >= 0; i--) drawObject(objects[i], 1 / objects[i].w);
    objects.forEach((object) => { if (object.detectedAt !== null) drawBox(object, 1 / object.w); });
    cx.fillStyle = gradient(horizon - 6, horizon + 40, "rgba(182,220,208,.35)", "rgba(182,220,208,0)");
    cx.fillRect(0, horizon - 6, width, 46);
  }
  function size() {
    const rect = canvas.parentNode.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = rect.width; height = rect.height;
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    cx.setTransform(dpr, 0, 0, dpr, 0, 0);
    horizon = height * .4; vanishingX = width * .62; halfWidth = width * .44;
    mountains = [];
    for (let x = 0, y = 0; x <= width + 60; x += 60) {
      y = Math.max(18, Math.min(70, y * .6 + Math.random() * 60)); mountains.push([x, y]);
    }
    draw();
  }
  function schedule() {
    if (!destroyed && !paused && !document.hidden && request === null) request = requestAnimationFrame(frame);
  }
  function frame(now) {
    request = null;
    if (destroyed || paused || document.hidden) return;
    const dt = last === null ? 0 : Math.min((now - last) / 1000, .05);
    last = now; elapsed += dt * 1000; offset += dt * 1.15; nextSpawn -= dt;
    if (nextSpawn <= 0) {
      const type = Math.floor(Math.random() * 4);
      objects.push({ type, u: Math.random() * 1.3 - .65, w: 9, detectedAt: null, points: shape(type) });
      nextSpawn = 1 + Math.random() * .9;
    }
    let changed = false;
    objects.forEach((object) => {
      object.w -= dt * 1.15;
      if (object.detectedAt === null && 1 / object.w > .45) {
        object.detectedAt = elapsed; object.confidence = .55 + Math.random() * .4;
        found[object.type]++; changed = true;
      }
    });
    objects = objects.filter((object) => object.w > .85);
    if (changed) onCounts([...found]);
    draw(); schedule();
  }
  function stop() {
    if (request !== null) cancelAnimationFrame(request);
    request = null; last = null;
  }
  function visibility() { stop(); schedule(); }
  const observer = typeof ResizeObserver === "function" ? new ResizeObserver(size) : null;
  observer?.observe(canvas.parentNode);
  window.addEventListener("resize", size);
  document.addEventListener("visibilitychange", visibility);
  size(); schedule();
  return {
    setPaused(value) { paused = value; stop(); schedule(); },
    destroy() {
      destroyed = true; stop(); observer?.disconnect();
      window.removeEventListener("resize", size);
      document.removeEventListener("visibilitychange", visibility);
    },
  };
}
