import { afterEach, expect, it, vi } from "vitest";
import { createRoadHero, ROAD_CLASSES } from "./roadHeroCanvas";

// SYNTHETIC Canvas/clock only: no dataset or detector is involved.
const engines = [];
afterEach(() => engines.splice(0).forEach((engine) => engine.destroy()));
function setup() {
  const labels = [], colors = [], frames = new Map();
  let sequence = 0, now = 0;
  const noop = () => {};
  const cx = Object.fromEntries(["setTransform", "beginPath", "moveTo", "lineTo", "closePath", "fill", "fillRect", "save", "restore", "translate", "scale", "stroke"].map((key) => [key, noop]));
  cx.ellipse = vi.fn();
  cx.createLinearGradient = () => ({ addColorStop: (_, color) => colors.push(color) });
  cx.measureText = () => ({ width: 50 });
  cx.fillText = (text) => labels.push(text);
  const parent = { getBoundingClientRect: () => ({ width: 1000, height: 380 }) };
  const canvas = { getContext: () => cx, parentNode: parent };
  vi.stubGlobal("requestAnimationFrame", (fn) => { frames.set(++sequence, fn); return sequence; });
  vi.stubGlobal("cancelAnimationFrame", (id) => frames.delete(id));
  const counts = vi.fn();
  const engine = createRoadHero(canvas, { onCounts: counts });
  engines.push(engine);
  const tick = (steps = 1) => {
    for (let step = 0; step < steps; step++) {
      now += 50;
      const pending = [...frames.values()]; frames.clear();
      pending.forEach((fn) => fn(now));
    }
  };
  return { engine, cx, frames, tick, counts, labels, colors, canvas, parent };
}

it.each([0, 1, 2, 3])("draws supplied defect type %i, its box and illustrative counter", (type) => {
  vi.spyOn(Math, "random").mockReturnValue((type + .1) / 4);
  const { tick, counts, labels, colors, cx } = setup();
  tick(150);
  expect(counts).toHaveBeenCalled();
  expect(counts.mock.lastCall[0][type]).toBeGreaterThan(0);
  expect(labels.some((text) => text.startsWith(ROAD_CLASSES[type][0] + " "))).toBe(true);
  expect(colors).toContain("#203b3e");
  expect(colors).toContain("#1a2527");
  if (type === 3) expect(cx.ellipse).toHaveBeenCalled();
});

it("freezes counters and RAF while paused, resumes once, and cancels on disposal", () => {
  const { engine, frames, tick, counts } = setup();
  tick(150);
  const before = counts.mock.calls.length;
  engine.setPaused(true);
  expect(frames.size).toBe(0);
  tick(300);
  expect(counts).toHaveBeenCalledTimes(before);
  engine.setPaused(false); engine.setPaused(false);
  expect(frames.size).toBe(1);
  tick(150);
  expect(counts.mock.calls.length).toBeGreaterThan(before);
  engine.destroy();
  expect(frames.size).toBe(0);
  window.dispatchEvent(new Event("resize"));
  expect(frames.size).toBe(0);
});

it("redraws a resized paused Canvas at bounded device pixel ratio without changing counters", () => {
  vi.stubGlobal("devicePixelRatio", 3);
  const { engine, canvas, parent, counts } = setup();
  engine.setPaused(true);
  expect(canvas.width).toBe(2000);
  parent.getBoundingClientRect = () => ({ width: 375, height: 300 });
  window.dispatchEvent(new Event("resize"));
  expect(canvas.width).toBe(750);
  expect(canvas.height).toBe(600);
  expect(counts).not.toHaveBeenCalled();
});

it("stops in a hidden tab and resumes without simulating elapsed background time", () => {
  const { frames, tick, counts } = setup();
  tick();
  vi.spyOn(document, "hidden", "get").mockReturnValue(true);
  document.dispatchEvent(new Event("visibilitychange"));
  expect(frames.size).toBe(0);
  tick(1000);
  vi.spyOn(document, "hidden", "get").mockReturnValue(false);
  document.dispatchEvent(new Event("visibilitychange"));
  expect(frames.size).toBe(1);
  tick();
  expect(counts).not.toHaveBeenCalled();
});

it("supports missing Canvas without starting an animation", () => {
  const raf = vi.fn(); vi.stubGlobal("requestAnimationFrame", raf);
  const engine = createRoadHero({ getContext: () => null });
  engine.setPaused(true); engine.destroy();
  expect(raf).not.toHaveBeenCalled();
});
