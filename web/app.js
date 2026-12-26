import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

// ---- Config ----
const W = 720;
const H = 1280;
const BOX_CX = W / 2;
const BOX_CY = 855;

const EMA_ALPHA = 0.42;
const PINCH_GRAB_PX = 68;
const PINCH_RELEASE_PX = 95;

const SMILE_THRESHOLD = 0.28;
const SMILE_CHARGE_RATE = 0.85;
const SMILE_DECAY_RATE = 0.14;
const SMILE_HOLD_S = 0.45;

const RIBBON_PULL_PX = 95;
const LID_LIFT_PX = 75;

const HAT_SNAP_RADIUS_PX = 240;
const HAT_SCALE_MULTIPLIER = 1.92;
// Exact pixel center of the white fur brim inside assets/santa_hat.png (640x500)
const HAT_BRIM_OFFSET_X = 299 - 320; // -21px (pom-pom extends right)
const HAT_BRIM_OFFSET_Y = 382 - 250; // +132px (brim sits near bottom)

const SPARKLER_MAX_PTS = 160;
const SPARKLER_FADE_S = 4.5;

const VOUCHER_W = 500;
const VOUCHER_H = 230;
const VOUCHER_CX = W / 2;
const VOUCHER_CY = 855;
const SCRATCH_RADIUS = 32;
const NO_REPEL_RADIUS = 115;

const VOUCHER_TEXT = "1x FREE POPCORN & SNACKS";
const VOUCHER_SUB = "Redeemable on movie night · Valid forever";
const DATE_PROMPT = "Movie Date This Weekend?";
const CONFIRMED_TEXT = "SEAT RESERVED — DATE LOCKED IN";
const CONFIRMED_SUB = "Row G · Seats 12 & 13 · Popcorn Included";

const FACE_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
];
const HAND_BONES = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17],
];

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const startOverlay = document.getElementById("start-overlay");
const startBtn = document.getElementById("start-btn");
const statusMsg = document.getElementById("status-msg");

// Offscreen canvas for scratch-off foil
const foilCanvas = document.createElement("canvas");
foilCanvas.width = VOUCHER_W;
foilCanvas.height = VOUCHER_H;
const foilCtx = foilCanvas.getContext("2d", { willReadFrequently: true });
let foilBaselineCleared = 0;

// ---- Web Audio API (zero-latency & iOS Safari unlocked!) ----
let audioCtx = null;
const audioBuffers = {};
let audioMuted = false;

async function initAudio() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    audioCtx = new AudioCtx();
    if (audioCtx.state === "suspended") await audioCtx.resume();
    await Promise.all(
      ["unlock", "ribbon", "pop", "snap", "sparkle", "confirm", "button"].map(async (name) => {
        try {
          const resp = await fetch(`assets/sfx/${name}.wav`);
          if (!resp.ok) return;
          const arr = await resp.arrayBuffer();
          audioBuffers[name] = await audioCtx.decodeAudioData(arr);
        } catch {}
      })
    );
  } catch {
    audioCtx = null;
  }
}

function playSfx(name, vol = 0.65) {
  if (audioMuted || !audioCtx || !audioBuffers[name]) return;
  try {
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    const src = audioCtx.createBufferSource();
    src.buffer = audioBuffers[name];
    const gain = audioCtx.createGain();
    gain.gain.value = clamp(vol, 0, 1);
    src.connect(gain);
    gain.connect(audioCtx.destination);
    src.start(0);
  } catch {}
}

// ---- Load PNG Assets ----
function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load ${src}`));
    img.src = src;
  });
}

let sprites = {};
let faceLandmarker = null;
let handLandmarker = null;
let rafId = null;

// ---- Helpers ----
const dist = (ax, ay, bx, by) => Math.hypot(ax - bx, ay - by);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function drawSprite(img, cx, cy, scale = 1, angleDeg = 0, opacity = 1) {
  if (!img || opacity <= 0.01 || scale <= 0.01) return;
  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.translate(cx, cy);
  if (angleDeg) ctx.rotate((angleDeg * Math.PI) / 180);
  const sw = img.width * scale;
  const sh = img.height * scale;
  ctx.drawImage(img, -sw / 2, -sh / 2, sw, sh);
  ctx.restore();
}

function drawHatOnForehead(img, fx, fy, scale, rollDeg) {
  if (!img || scale <= 0.01) return;
  // Rotate directly around the fur brim center so tilting your head keeps it pinned!
  ctx.save();
  ctx.translate(fx, fy);
  ctx.rotate((rollDeg * Math.PI) / 180);
  const sw = img.width * scale;
  const sh = img.height * scale;
  const pivotX = (img.width / 2 + HAT_BRIM_OFFSET_X) * scale;
  const pivotY = (img.height / 2 + HAT_BRIM_OFFSET_Y) * scale;
  ctx.drawImage(img, -pivotX, -pivotY, sw, sh);
  ctx.restore();
}

function drawText(text, x, y, size = 20, color = "#fffaf2", weight = 500, alpha = 1) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.font = `${weight} ${size}px -apple-system, BlinkMacSystemFont, "SF Pro Display", "Avenir Next", sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.shadowColor = "rgba(0,0,0,0.48)";
  ctx.shadowBlur = 8;
  ctx.shadowOffsetY = 2;
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
  ctx.restore();
}

function roundRectPath(c, x, y, w, h, r) {
  c.beginPath();
  c.moveTo(x + r, y);
  c.arcTo(x + w, y, x + w, y + h, r);
  c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r);
  c.arcTo(x, y, x + w, y, r);
  c.closePath();
}

function drawPill(text, cx, cy, w, h, bg, border, fg, size = 20) {
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.28)";
  ctx.shadowBlur = 12;
  ctx.shadowOffsetY = 4;
  roundRectPath(ctx, cx - w / 2, cy - h / 2, w, h, h / 2);
  ctx.fillStyle = bg;
  ctx.fill();
  ctx.restore();

  if (border) {
    ctx.save();
    roundRectPath(ctx, cx - w / 2, cy - h / 2, w, h, h / 2);
    ctx.strokeStyle = border;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
  }

  ctx.save();
  ctx.font = `500 ${size}px -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = fg;
  ctx.fillText(text, cx, cy + 1);
  ctx.restore();
}

function drawProgressBar(cx, cy, w, progress, label) {
  const p = clamp(progress, 0, 1);
  const bh = 12;
  ctx.save();
  roundRectPath(ctx, cx - w / 2, cy - bh / 2, w, bh, bh / 2);
  ctx.fillStyle = "rgba(255,250,244,0.25)";
  ctx.fill();
  if (p > 0.01) {
    const fw = Math.max(bh, w * p);
    roundRectPath(ctx, cx - w / 2, cy - bh / 2, fw, bh, bh / 2);
    ctx.fillStyle = p >= 0.99 ? "#c6f3d8" : "#ffebb6";
    ctx.fill();
  }
  ctx.restore();
  drawText(label, cx, cy - 26, 18, "#fffaf2", 500);
}

function drawGlowBeam(cx, by, intensity, spread = 190, height = 340) {
  const t = clamp(intensity, 0, 1);
  if (t <= 0.02) return;
  ctx.save();
  const grad = ctx.createLinearGradient(cx, by, cx, by - height * (0.5 + 0.5 * t));
  grad.addColorStop(0, `rgba(255, 224, 130, ${0.48 * t})`);
  grad.addColorStop(0.55, `rgba(255, 200, 95, ${0.18 * t})`);
  grad.addColorStop(1, "rgba(255, 200, 95, 0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(cx - 110, by);
  ctx.lineTo(cx + 110, by);
  ctx.lineTo(cx + spread, by - height * (0.5 + 0.5 * t));
  ctx.lineTo(cx - spread, by - height * (0.5 + 0.5 * t));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawTensionLine(x0, y0, x1, y1, ratio) {
  const r = clamp(ratio, 0, 1);
  if (r <= 0.04) return;
  ctx.save();
  ctx.strokeStyle = `rgba(255, 225, 135, ${0.35 + 0.55 * r})`;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
  ctx.restore();
}

// ---- Particle System ----
let particles = [];
let snowflakes = [];
let snowActive = false;

const CONFETTI_COLS = ["#ffd766", "#dc3048", "#5cf0b9", "#ff7698", "#66e6ff", "#fff8ec"];

function startSnow(count = 85) {
  if (snowActive) return;
  snowActive = true;
  snowflakes = Array.from({ length: count }, () => ({
    x: Math.random() * W,
    y: Math.random() * H,
    vx: (Math.random() - 0.5) * 32,
    vy: 42 + Math.random() * 72,
    r: 2 + Math.random() * 3.5,
    a: 0.35 + Math.random() * 0.5,
    ph: Math.random() * Math.PI * 2,
    sp: 0.8 + Math.random() * 1.4,
  }));
}

function spawnConfetti(x, y, count = 95, speed = 520) {
  for (let i = 0; i < count; i++) {
    const ang = Math.random() < 0.65
      ? -Math.PI * (0.08 + Math.random() * 0.84)
      : Math.random() * Math.PI * 2;
    const mag = speed * (0.35 + Math.random() * 0.65);
    particles.push({
      kind: "confetti",
      x: x + (Math.random() - 0.5) * 28,
      y: y + (Math.random() - 0.5) * 16,
      vx: Math.cos(ang) * mag,
      vy: Math.sin(ang) * mag - 110,
      size: 6 + Math.random() * 7,
      col: CONFETTI_COLS[(Math.random() * CONFETTI_COLS.length) | 0],
      life: 1.8 + Math.random() * 1.4,
      maxLife: 3.2,
      g: 640,
      drag: 0.985,
      ang: Math.random() * Math.PI * 2,
      spin: (Math.random() - 0.5) * 14,
    });
  }
}

function spawnShatter(x, y, count = 42) {
  const cols = ["#ffd766", "#ffe8a0", "#dce4f0", "#ffffff"];
  for (let i = 0; i < count; i++) {
    const ang = Math.random() * Math.PI * 2;
    const mag = 140 + Math.random() * 320;
    const life = 0.65 + Math.random() * 0.7;
    particles.push({
      kind: "shard",
      x, y,
      vx: Math.cos(ang) * mag,
      vy: Math.sin(ang) * mag - 80,
      size: 5 + Math.random() * 8,
      col: cols[(Math.random() * cols.length) | 0],
      life, maxLife: life,
      g: 720, drag: 0.97,
      ang: Math.random() * Math.PI * 2,
      spin: (Math.random() - 0.5) * 18,
    });
  }
}

function spawnSpark(x, y, count = 3) {
  if (particles.length > 420) return;
  const cols = ["#ffe388", "#ffd066", "#fff2c2", "#ffffff"];
  for (let i = 0; i < count; i++) {
    const ang = Math.random() * Math.PI * 2;
    const mag = 22 + Math.random() * 85;
    const life = 0.35 + Math.random() * 0.55;
    particles.push({
      kind: "spark",
      x: x + (Math.random() - 0.5) * 8,
      y: y + (Math.random() - 0.5) * 8,
      vx: Math.cos(ang) * mag,
      vy: Math.sin(ang) * mag - 25,
      size: 2 + Math.random() * 3.5,
      col: cols[(Math.random() * cols.length) | 0],
      life, maxLife: life,
      g: 120, drag: 0.95,
      ang: 0, spin: 0,
    });
  }
}

function updateAndDrawParticles(dt) {
  if (snowActive) {
    ctx.save();
    for (const f of snowflakes) {
      f.ph += f.sp * dt;
      f.x += (f.vx + Math.sin(f.ph) * 18) * dt;
      f.y += f.vy * dt;
      if (f.y > H + 12 || f.x < -16 || f.x > W + 16) {
        f.x = Math.random() * W;
        f.y = -12;
      }
      ctx.fillStyle = `rgba(255,252,246,${f.a})`;
      ctx.beginPath();
      ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  const next = [];
  for (const p of particles) {
    p.life -= dt;
    if (p.life <= 0) continue;
    p.vy += p.g * dt;
    const d = Math.pow(p.drag, dt * 60);
    p.vx *= d;
    p.vy *= d;
    p.x += p.vx * dt;
    p.y += p.vy * dt;
    p.ang += p.spin * dt;
    const a = clamp(p.life / p.maxLife, 0, 1);

    ctx.save();
    ctx.globalAlpha = a;
    ctx.translate(p.x, p.y);
    ctx.rotate(p.ang);
    ctx.fillStyle = p.col;
    if (p.kind === "confetti") {
      ctx.fillRect(-p.size * 0.6, -p.size * 0.35, p.size * 1.2, p.size * 0.7);
    } else if (p.kind === "shard") {
      ctx.beginPath();
      ctx.moveTo(p.size, 0);
      ctx.lineTo(-p.size * 0.7, -p.size * 0.6);
      ctx.lineTo(-p.size * 0.5, p.size * 0.7);
      ctx.closePath();
      ctx.fill();
    } else {
      ctx.beginPath();
      ctx.arc(0, 0, p.size * a, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    next.push(p);
  }
  particles = next;
}

// ---- Tracking state with EMA smoothing & hysteresis ----
let smoothIdx = null;
let smoothPinch = null;
let smoothForehead = null;
let headWidthEma = null;
let headRollEma = null;
let isPinching = false;
let faceMissingTime = 0;
let lastDetectTsMs = 0;

// Touch/mouse pointer fallback state (works seamlessly on phones too!)
let pointerDown = false;
let pointerPt = null;

function ema2(prev, x, y, a) {
  if (!prev) return [x, y];
  return [a * x + (1 - a) * prev[0], a * y + (1 - a) * prev[1]];
}

// ---- FSM State ----
const GIFT_SEQ = ["hat", "wand", "voucher", "date"];
let state = "LOCKED"; // LOCKED, WRAPPED, LID_LIFT, EXPLORE, CONFIRMED
let elapsed = 0;
let stateTime = 0;
let showLandmarks = false;

let smileProgress = 0;
let smileHold = 0;

let ribbonPos = [BOX_CX, BOX_CY - 10];
let ribbonGrabbed = false;
let ribbonFlying = false;
let ribbonVel = [0, 0];
let ribbonOpacity = 1;

let lidPos = [BOX_CX, BOX_CY - 122];
let lidGrabbed = false;
let lidPopped = false;
let lidVel = [0, 0];
let lidAngle = 0;
let lidSpin = 165;
let lidOpacity = 1;
let boxRecoil = 0;
let boxGlowFlash = 0;

let giftIndex = 0;
let giftUnwrapped = false;
let spawnPos = [BOX_CX, BOX_CY - 80];
let spawnGrabbed = false;
let spawnTimer = 0;
let flyingMiniLids = [];
let lastSwitchT = -1;

let hatPos = [W / 2, 820];
let hatGrabbed = false;
let hatWorn = false;
let hatNextTimer = 0;

let sparklerPts = [];
let lastSparkSfx = -1;

let lastScratchPt = null;
let voucherPct = 0;
let voucherEnteredAt = 0;

const yesPos = [W / 2 - 124, 920];
let noPos = [W / 2 + 128, 920];
let noTarget = [W / 2 + 128, 920];
let noLastDodge = -1;

const replayPillPos = [W / 2, 1135];

function countClearedFoilSamples() {
  const data = foilCtx.getImageData(0, 0, VOUCHER_W, VOUCHER_H).data;
  let cleared = 0;
  let total = 0;
  for (let i = 3; i < data.length; i += 16) {
    total++;
    if (data[i] < 40) cleared++;
  }
  return { cleared, total };
}

function resetFoil() {
  foilCtx.clearRect(0, 0, VOUCHER_W, VOUCHER_H);
  if (sprites.foil) {
    foilCtx.drawImage(sprites.foil, 0, 0, VOUCHER_W, VOUCHER_H);
  }
  const { cleared } = countClearedFoilSamples();
  foilBaselineCleared = cleared;
  lastScratchPt = null;
  voucherPct = 0;
}

function scratchAt(ix, iy) {
  const lx = ix - (VOUCHER_CX - VOUCHER_W / 2);
  const ly = iy - (VOUCHER_CY - VOUCHER_H / 2);
  if (lx >= 0 && lx < VOUCHER_W && ly >= 0 && ly < VOUCHER_H) {
    foilCtx.save();
    foilCtx.globalCompositeOperation = "destination-out";
    foilCtx.lineCap = "round";
    if (lastScratchPt) {
      foilCtx.lineWidth = SCRATCH_RADIUS * 2;
      foilCtx.beginPath();
      foilCtx.moveTo(lastScratchPt[0], lastScratchPt[1]);
      foilCtx.lineTo(lx, ly);
      foilCtx.stroke();
    }
    foilCtx.beginPath();
    foilCtx.arc(lx, ly, SCRATCH_RADIUS, 0, Math.PI * 2);
    foilCtx.fill();
    foilCtx.restore();
    lastScratchPt = [lx, ly];
    spawnSpark(ix, iy, 2);
    if (voucherPct < 0.99) {
      const { cleared, total } = countClearedFoilSamples();
      const denom = Math.max(1, total - foilBaselineCleared);
      voucherPct = clamp((cleared - foilBaselineCleared) / denom, 0, 1);
    }
  } else {
    lastScratchPt = null;
  }
}

function dodgeNoButton(fromX, fromY) {
  noLastDodge = elapsed;
  for (let t = 0; t < 24; t++) {
    const nx = 115 + Math.random() * (W - 230);
    const ny = 690 + Math.random() * 290;
    if (
      dist(nx, ny, fromX, fromY) > NO_REPEL_RADIUS * 1.65 &&
      dist(nx, ny, yesPos[0], yesPos[1]) > 180
    ) {
      noTarget = [nx, ny];
      break;
    }
  }
  playSfx("button", 0.45);
}

function resetApp() {
  state = "LOCKED";
  stateTime = 0;
  smileProgress = 0;
  smileHold = 0;
  ribbonPos = [BOX_CX, BOX_CY - 10];
  ribbonGrabbed = false;
  ribbonFlying = false;
  ribbonOpacity = 1;
  lidPos = [BOX_CX, BOX_CY - 122];
  lidGrabbed = false;
  lidPopped = false;
  lidAngle = 0;
  lidOpacity = 1;
  boxRecoil = 0;
  boxGlowFlash = 0;
  giftIndex = 0;
  giftUnwrapped = false;
  spawnPos = [BOX_CX, BOX_CY - 80];
  spawnGrabbed = false;
  spawnTimer = 0;
  flyingMiniLids = [];
  hatPos = [W / 2, 820];
  hatGrabbed = false;
  hatWorn = false;
  hatNextTimer = 0;
  sparklerPts = [];
  resetFoil();
  noPos = [W / 2 + 128, 920];
  noTarget = [W / 2 + 128, 920];
  particles = [];
  snowflakes = [];
  snowActive = false;
  lastSwitchT = elapsed;
}

function spawnNextGift() {
  giftIndex = Math.min(GIFT_SEQ.length - 1, giftIndex + 1);
  giftUnwrapped = false;
  spawnGrabbed = false;
  spawnTimer = 0;
  hatNextTimer = 0;
  spawnPos = [W / 2, 920];
  lastScratchPt = null;
  if (GIFT_SEQ[giftIndex] === "voucher") voucherEnteredAt = elapsed;
  spawnSpark(W / 2, 820, 22);
  playSfx("snap", 0.55);
}

function spawnMiniLidPop(x, y) {
  flyingMiniLids.push({
    x, y: y - 26,
    vx: (Math.random() - 0.5) * 260,
    vy: -430 - Math.random() * 110,
    angle: (Math.random() - 0.5) * 14,
    spin: (Math.random() < 0.5 ? -1 : 1) * (190 + Math.random() * 120),
    opacity: 1,
    scale: 0.44,
  });
}

function advanceState() {
  if (state === "LOCKED") {
    spawnShatter(BOX_CX, BOX_CY - 60, 42);
    playSfx("unlock");
    state = "WRAPPED";
    stateTime = 0;
  } else if (state === "WRAPPED") {
    playSfx("ribbon");
    ribbonFlying = true;
    ribbonVel = [480, -340];
    boxRecoil = 1;
    state = "LID_LIFT";
    stateTime = 0;
  } else if (state === "LID_LIFT") {
    playSfx("pop");
    spawnConfetti(BOX_CX, BOX_CY - 120, 115);
    startSnow();
    lidPopped = true;
    lidVel = [180, -780];
    lidSpin = 180;
    boxGlowFlash = 1;
    giftIndex = 0;
    giftUnwrapped = false;
    spawnPos = [BOX_CX, BOX_CY - 80];
    state = "EXPLORE";
    stateTime = 0;
  } else if (state === "EXPLORE") {
    if (giftIndex < GIFT_SEQ.length - 1) {
      spawnNextGift();
    } else if (!giftUnwrapped) {
      giftUnwrapped = true;
      playSfx("pop");
      spawnConfetti(W / 2, 780, 90, 520);
    } else {
      playSfx("confirm");
      spawnConfetti(W / 2, 760, 140, 620);
      state = "CONFIRMED";
      stateTime = 0;
    }
  } else if (state === "CONFIRMED") {
    resetApp();
  }
}

// ---- Render Cards ----
function drawVoucherUnderlay() {
  const x = VOUCHER_CX - VOUCHER_W / 2;
  const y = VOUCHER_CY - VOUCHER_H / 2;
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.4)";
  ctx.shadowBlur = 18;
  ctx.shadowOffsetY = 8;
  roundRectPath(ctx, x, y, VOUCHER_W, VOUCHER_H, 24);
  ctx.fillStyle = "#181224";
  ctx.fill();
  ctx.restore();

  roundRectPath(ctx, x, y, VOUCHER_W, VOUCHER_H, 24);
  ctx.strokeStyle = "#ffd766";
  ctx.lineWidth = 3;
  ctx.stroke();

  roundRectPath(ctx, x + 12, y + 12, VOUCHER_W - 24, VOUCHER_H - 24, 16);
  ctx.strokeStyle = "rgba(255,215,102,0.45)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  drawText("SECRET SANTA GOLDEN TICKET", VOUCHER_CX, y + 48, 17, "#ffd766", 600);
  drawText(VOUCHER_TEXT, VOUCHER_CX, y + 112, 26, "#fffcf2", 700);
  drawText(VOUCHER_SUB, VOUCHER_CX, y + 168, 17, "#8af5c8", 400);
}

function drawDateInviteCard() {
  const cw = 540, ch = 310;
  const x = W / 2 - cw / 2;
  const y = 835 - ch / 2;
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.38)";
  ctx.shadowBlur = 22;
  ctx.shadowOffsetY = 10;
  roundRectPath(ctx, x, y, cw, ch, 24);
  ctx.fillStyle = "rgba(252,247,238,0.96)";
  ctx.fill();
  ctx.restore();

  roundRectPath(ctx, x, y, cw, ch, 24);
  ctx.strokeStyle = "rgba(210,190,160,0.9)";
  ctx.lineWidth = 2;
  ctx.stroke();

  roundRectPath(ctx, x + 12, y + 12, cw - 24, ch - 24, 16);
  ctx.strokeStyle = "rgba(216,198,170,0.7)";
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = '400 16px -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif';
  ctx.fillStyle = "#966052";
  ctx.fillText("one last thing...", W / 2, y + 48);

  ctx.font = '700 31px -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif';
  ctx.fillStyle = "#261c1a";
  ctx.fillText(DATE_PROMPT, W / 2, y + 104);

  ctx.font = '400 17px -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif';
  ctx.fillStyle = "#766a62";
  ctx.fillText("tap to answer", W / 2, y + 154);
  ctx.restore();
}

function drawConfirmedTicket(pulseScale) {
  const cw = 560, ch = 216;
  ctx.save();
  ctx.translate(W / 2, 875);
  ctx.scale(pulseScale, pulseScale);

  const x = -cw / 2, y = -ch / 2;
  ctx.shadowColor = "rgba(0,0,0,0.4)";
  ctx.shadowBlur = 24;
  ctx.shadowOffsetY = 10;
  roundRectPath(ctx, x, y, cw, ch, 20);
  ctx.fillStyle = "rgba(252,247,238,0.97)";
  ctx.fill();
  ctx.shadowColor = "transparent";

  roundRectPath(ctx, x, y, cw, ch, 20);
  ctx.strokeStyle = "rgba(185,58,66,0.9)";
  ctx.lineWidth = 2;
  ctx.stroke();

  roundRectPath(ctx, x + 10, y + 10, cw - 20, ch - 20, 14);
  ctx.strokeStyle = "rgba(208,184,152,0.75)";
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = '700 15px -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif';
  ctx.fillStyle = "#b9343e";
  ctx.fillText("ADMIT TWO  ·  CONFIRMED", 0, y + 48);

  ctx.font = '700 25px -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif';
  ctx.fillStyle = "#241a18";
  ctx.fillText(CONFIRMED_TEXT, 0, y + 102);

  ctx.font = '400 18px -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif';
  ctx.fillStyle = "#766458";
  ctx.fillText(CONFIRMED_SUB, 0, y + 152);
  ctx.restore();
}

// ---- Sparkler Trail (3-layer realistic bloom) ----
function renderSparklerTrail() {
  sparklerPts = sparklerPts.filter((pt) => elapsed - pt[2] <= SPARKLER_FADE_S);
  if (sparklerPts.length < 2) return;

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (let i = 1; i < sparklerPts.length; i++) {
    const [x0, y0] = sparklerPts[i - 1];
    const [x1, y1, t1] = sparklerPts[i];
    if (dist(x0, y0, x1, y1) > 165) continue;
    const a = Math.pow(clamp(1 - (elapsed - t1) / SPARKLER_FADE_S, 0, 1), 1.15);

    ctx.strokeStyle = `rgba(255, 145, 35, ${0.28 * a})`;
    ctx.lineWidth = 22 * a;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();

    ctx.strokeStyle = `rgba(255, 224, 115, ${0.65 * a})`;
    ctx.lineWidth = 9 * a;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();

    ctx.strokeStyle = `rgba(255, 253, 245, ${0.95 * a})`;
    ctx.lineWidth = 3.2 * a;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  }
  ctx.restore();
}

// ---- Video + Tracking ----
let lastFrameT = performance.now();
let lastVideoTime = -1;
let latestFace = { detected: false, smile: 0, raw: [] };
let latestHand = { detected: false, idx: null, pinch: null, isPinching: false, raw: [] };

function drawMirroredVideo() {
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const targetAspect = W / H;
  const srcAspect = vw / vh;

  let sx = 0, sy = 0, sw = vw, sh = vh;
  if (srcAspect > targetAspect) {
    sw = vh * targetAspect;
    sx = (vw - sw) / 2;
  } else {
    sh = vw / targetAspect;
    sy = (vh - sh) / 2;
  }
  ctx.save();
  ctx.translate(W, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, W, H);
  ctx.restore();

  const vig = ctx.createRadialGradient(W / 2, H / 2, H * 0.22, W / 2, H / 2, H * 0.72);
  vig.addColorStop(0, "rgba(0,0,0,0)");
  vig.addColorStop(1, "rgba(10,6,10,0.42)");
  ctx.fillStyle = vig;
  ctx.fillRect(0, 0, W, H);
}

function normToCanvas(p) {
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const targetAspect = W / H;
  const srcAspect = vw / vh;
  let x = p.x;
  let y = p.y;
  if (srcAspect > targetAspect) {
    const visibleFrac = targetAspect / srcAspect;
    x = (x - (1 - visibleFrac) / 2) / visibleFrac;
  } else {
    const visibleFrac = srcAspect / targetAspect;
    y = (y - (1 - visibleFrac) / 2) / visibleFrac;
  }
  return [(1 - x) * W, y * H];
}

function runTracking(now, dt) {
  if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;

  // Strictly monotonic integer timestamp prevents MediaPipe VIDEO-mode crashes
  const tsMs = Math.max(lastDetectTsMs + 1, Math.round(now));
  lastDetectTsMs = tsMs;

  if (faceLandmarker) {
    try {
      const fr = faceLandmarker.detectForVideo(video, tsMs);
      if (fr.faceLandmarks && fr.faceLandmarks.length > 0) {
        faceMissingTime = 0;
        const lm = fr.faceLandmarks[0];
        let sl = 0, sr = 0;
        if (fr.faceBlendshapes && fr.faceBlendshapes.length > 0) {
          for (const c of fr.faceBlendshapes[0].categories) {
            if (c.categoryName === "mouthSmileLeft") sl = c.score;
            if (c.categoryName === "mouthSmileRight") sr = c.score;
          }
        }
        const le = normToCanvas(lm[33]);
        const re = normToCanvas(lm[263]);
        const fh = normToCanvas(lm[10]);
        const tl = normToCanvas(lm[234]);
        const tr = normToCanvas(lm[454]);
        const dx = le[0] - re[0];
        const dy = le[1] - re[1];
        const roll = (Math.atan2(dy, dx) * 180) / Math.PI;
        const rawW = dist(tl[0], tl[1], tr[0], tr[1]);
        const upX = Math.sin((roll * Math.PI) / 180);
        const upY = -Math.cos((roll * Math.PI) / 180);

        smoothForehead = ema2(smoothForehead, fh[0] + upX * rawW * 0.05, fh[1] + upY * rawW * 0.05, 0.32);
        headWidthEma = headWidthEma == null ? rawW : 0.3 * rawW + 0.7 * headWidthEma;
        headRollEma = headRollEma == null ? roll : 0.3 * roll + 0.7 * headRollEma;
        latestFace = {
          detected: true,
          smile: 0.5 * (sl + sr),
          forehead: smoothForehead,
          headWidth: headWidthEma,
          roll: headRollEma,
          raw: lm.map(normToCanvas),
        };
      } else {
        faceMissingTime += dt;
        if (faceMissingTime > 0.8) {
          smoothForehead = null;
          headWidthEma = null;
          headRollEma = null;
        }
        latestFace = { detected: false, smile: 0, raw: [] };
      }
    } catch {}
  }

  if (handLandmarker) {
    try {
      const hr = handLandmarker.detectForVideo(video, tsMs);
      if (hr.landmarks && hr.landmarks.length > 0) {
        const lm = hr.landmarks[0];
        const th = normToCanvas(lm[4]);
        const ix = normToCanvas(lm[8]);
        const d = dist(th[0], th[1], ix[0], ix[1]);
        smoothIdx = ema2(smoothIdx, ix[0], ix[1], EMA_ALPHA);
        smoothPinch = ema2(smoothPinch, 0.5 * (th[0] + ix[0]), 0.5 * (th[1] + ix[1]), EMA_ALPHA);
        if (!isPinching && d < PINCH_GRAB_PX) isPinching = true;
        else if (isPinching && d > PINCH_RELEASE_PX) isPinching = false;

        latestHand = {
          detected: true,
          idx: smoothIdx,
          pinch: smoothPinch,
          isPinching,
          raw: lm.map(normToCanvas),
        };
      } else {
        isPinching = false;
        smoothIdx = null;
        smoothPinch = null;
        latestHand = { detected: false, idx: null, pinch: null, isPinching: false, raw: [] };
      }
    } catch {}
  }
}

function drawLandmarksOverlay() {
  if (!showLandmarks) return;
  ctx.save();
  if (latestFace.detected && latestFace.raw.length) {
    ctx.strokeStyle = "rgba(255,225,110,0.75)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    FACE_OVAL.forEach((idx, i) => {
      const p = latestFace.raw[idx];
      if (!p) return;
      if (i === 0) ctx.moveTo(p[0], p[1]);
      else ctx.lineTo(p[0], p[1]);
    });
    ctx.stroke();
  }
  if (latestHand.detected && latestHand.raw.length) {
    ctx.strokeStyle = "rgba(255,230,110,0.85)";
    ctx.lineWidth = 2;
    for (const [a, b] of HAND_BONES) {
      const pa = latestHand.raw[a], pb = latestHand.raw[b];
      if (!pa || !pb) continue;
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
    }
    latestHand.raw.forEach((p, i) => {
      ctx.fillStyle = (i === 4 || i === 8) ? "#64ffb4" : "#ffa064";
      ctx.beginPath(); ctx.arc(p[0], p[1], (i === 4 || i === 8) ? 6 : 3, 0, Math.PI * 2); ctx.fill();
    });
  }
  ctx.restore();
}

// Unified active pointer (prefers live hand tracking, falls back cleanly to touch/mouse drag)
function getActiveGrab() {
  if (latestHand.detected && latestHand.pinch && latestHand.isPinching) return latestHand.pinch;
  if (pointerDown && pointerPt) return pointerPt;
  return null;
}
function getActivePoint() {
  if (latestHand.detected && latestHand.idx) return latestHand.idx;
  if (pointerDown && pointerPt) return pointerPt;
  return null;
}

function tick(now) {
  rafId = requestAnimationFrame(tick);
  const dt = clamp((now - lastFrameT) / 1000, 0.001, 0.08);
  lastFrameT = now;
  elapsed += dt;
  stateTime += dt;

  runTracking(now, dt);
  drawMirroredVideo();

  // Persistent worn Santa Hat (pinned cleanly to brim center!)
  if (hatWorn && latestFace.detected && latestFace.forehead) {
    const [fx, fy] = latestFace.forehead;
    const hatScale = clamp((latestFace.headWidth / sprites.hat.width) * HAT_SCALE_MULTIPLIER, 0.38, 1.65);
    drawHatOnForehead(sprites.hat, fx, fy, hatScale, latestFace.roll);
  }

  // Flying ribbon animation
  if (ribbonFlying && ribbonOpacity > 0.02) {
    ribbonPos[0] += ribbonVel[0] * dt;
    ribbonPos[1] += ribbonVel[1] * dt;
    ribbonVel[1] += 600 * dt;
    ribbonOpacity = Math.max(0, ribbonOpacity - dt * 1.8);
    drawSprite(sprites.ribbon, ribbonPos[0], ribbonPos[1], 1, 18 + (1 - ribbonOpacity) * 45, ribbonOpacity);
  }

  const grabPt = getActiveGrab();
  const idxPt = getActivePoint();

  // FSM Rendering
  if (state === "LOCKED") {
    const bob = Math.sin(elapsed * 2.6) * 10;
    const bx = BOX_CX, by = BOX_CY + bob;
    drawSprite(sprites.boxBase, bx, by + 22);
    drawSprite(sprites.boxLid, bx, by - 118);
    drawSprite(sprites.ribbon, bx, by + 2);
    drawSprite(sprites.padlock, bx, by - 46, 0.88 + 0.04 * Math.sin(elapsed * 5));

    const smiling = latestFace.detected && latestFace.smile >= SMILE_THRESHOLD;
    smileProgress = clamp(smileProgress + (smiling ? SMILE_CHARGE_RATE : -SMILE_DECAY_RATE) * dt, 0, 1);
    if (smileProgress >= 0.995) {
      smileHold += dt;
      if (smileHold >= SMILE_HOLD_S) {
        spawnShatter(bx, by - 46, 48);
        playSfx("unlock");
        state = "WRAPPED";
        stateTime = 0;
      }
    } else {
      smileHold = 0;
    }
    const pct = Math.round(smileProgress * 100);
    drawProgressBar(W / 2, 1135, 360, smileProgress, smiling ? `keep smiling  ·  ${pct}%` : `smile to unlock  ·  ${pct}%`);
  } else if (state === "WRAPPED") {
    const bob = Math.sin(elapsed * 2.2) * 6;
    const bx = BOX_CX, by = BOX_CY + bob;

    if (grabPt) {
      const [px, py] = grabPt;
      if (!ribbonGrabbed && dist(px, py, ribbonPos[0], ribbonPos[1]) < 155) ribbonGrabbed = true;
      if (ribbonGrabbed) ribbonPos = [px, py];
    } else {
      ribbonGrabbed = false;
    }
    if (!ribbonGrabbed) {
      ribbonPos[0] += (bx - ribbonPos[0]) * Math.min(1, dt * 8);
      ribbonPos[1] += (by + 2 - ribbonPos[1]) * Math.min(1, dt * 8);
    }

    const dx = ribbonPos[0] - bx;
    const dy = ribbonPos[1] - (by + 2);
    const pull = Math.hypot(dx, dy);
    const ratio = clamp(pull / RIBBON_PULL_PX, 0, 1);
    const tugX = dx * 0.14 * ratio, tugY = dy * 0.08 * ratio;
    const tilt = clamp(dx * 0.045, -8, 8);

    drawSprite(sprites.boxBase, bx + tugX, by + 22 + tugY, 1 + 0.025 * ratio, tilt);
    drawSprite(sprites.boxLid, bx + tugX * 1.15, by - 118 + tugY, 1 + 0.025 * ratio, tilt * 1.1);
    if (pull > 14) {
      drawTensionLine(bx + tugX, by + 2 + tugY, ribbonPos[0], ribbonPos[1], ratio);
      if (ribbonGrabbed && Math.random() < 0.35) spawnSpark(ribbonPos[0], ribbonPos[1], 1);
    }
    drawSprite(sprites.ribbon, ribbonPos[0], ribbonPos[1], ribbonGrabbed ? 1.06 + 0.06 * ratio : 1, dx * 0.12);

    if (pull > RIBBON_PULL_PX) {
      const norm = Math.max(1, pull);
      ribbonFlying = true;
      ribbonVel = [(dx / norm) * 680, (dy / norm) * 420 - 280];
      boxRecoil = 1;
      playSfx("ribbon");
      spawnSpark(ribbonPos[0], ribbonPos[1], 26);
      state = "LID_LIFT";
      stateTime = 0;
    } else if (pull > 15) {
      drawProgressBar(W / 2, 1135, 320, ratio, "pull ribbon");
    } else {
      drawText("pull the ribbon to untie", W / 2, 1150, 20);
    }
  } else if (state === "LID_LIFT") {
    const baseX = BOX_CX, baseY = BOX_CY + 22, restY = BOX_CY - 118;
    if (grabPt) {
      const [px, py] = grabPt;
      if (!lidGrabbed && dist(px, py, lidPos[0], lidPos[1]) < 175) lidGrabbed = true;
      if (lidGrabbed) {
        lidPos[0] = baseX + (px - baseX) * 0.3;
        lidPos[1] = Math.min(restY + 12, py);
      }
    } else {
      lidGrabbed = false;
    }
    if (!lidGrabbed) {
      lidPos[0] += (baseX - lidPos[0]) * Math.min(1, dt * 7);
      lidPos[1] += (restY - lidPos[1]) * Math.min(1, dt * 7);
    }

    const lift = Math.max(0, restY - lidPos[1]);
    const ratio = clamp(lift / LID_LIFT_PX, 0, 1);
    const dip = boxRecoil > 0 ? Math.sin(boxRecoil * Math.PI) * 14 : 0;

    if (ratio > 0.04) {
      drawGlowBeam(baseX, baseY - 98 + dip, ratio, 205, 340);
      if (Math.random() < 0.25 + 0.45 * ratio) spawnSpark(baseX + (Math.random() - 0.5) * 180, baseY - 102 + dip, 1);
    }
    drawSprite(sprites.boxBase, baseX, baseY + dip, 1 - 0.025 * ratio + 0.03 * Math.sin(boxRecoil * Math.PI));
    drawSprite(sprites.boxLid, lidPos[0], lidPos[1] + dip * 0.5, lidGrabbed ? 1.04 + 0.05 * ratio : 1, clamp((lidPos[0] - baseX) * 0.16, -16, 16));

    if (lift > LID_LIFT_PX) {
      lidPopped = true;
      lidVel = [(Math.random() - 0.5) * 320, -860];
      lidSpin = (Math.random() < 0.5 ? -1 : 1) * (150 + Math.random() * 80);
      boxGlowFlash = 1;
      playSfx("pop");
      spawnConfetti(baseX, lidPos[1], 135, 610);
      startSnow(95);
      giftIndex = 0;
      giftUnwrapped = false;
      spawnPos = [BOX_CX, BOX_CY - 80];
      state = "EXPLORE";
      stateTime = 0;
    } else {
      drawProgressBar(W / 2, 1135, 320, ratio, "lift the lid");
    }
  } else if (state === "EXPLORE") {
    const gid = GIFT_SEQ[giftIndex];
    if (!giftUnwrapped && gid !== "voucher") {
      spawnTimer += dt;
      const ax = W / 2, ay = 825;
      const bob = Math.sin(elapsed * 2.2) * 10;
      const sway = Math.sin(elapsed * 1.5) * 4;
      let hovered = false;
      if (idxPt && dist(idxPt[0], idxPt[1], spawnPos[0], spawnPos[1]) < 145) hovered = true;

      if (grabPt) {
        const [px, py] = grabPt;
        if (!spawnGrabbed && dist(px, py, spawnPos[0], spawnPos[1]) < 155) {
          spawnGrabbed = true;
          playSfx("button", 0.4);
        }
        if (spawnGrabbed) spawnPos = [px, py];
      } else {
        spawnGrabbed = false;
      }

      if (!spawnGrabbed) {
        const sp = Math.min(1, dt * (spawnTimer < 0.7 ? 6.5 : 9));
        spawnPos[0] += (ax - spawnPos[0]) * sp;
        spawnPos[1] += (ay + bob - spawnPos[1]) * sp;
      }
      const [gx, gy] = spawnPos;
      const pull = dist(gx, gy, ax, ay);
      const ratio = clamp(pull / 58, 0, 1);

      if (spawnGrabbed && pull > 58) {
        spawnGrabbed = false;
        giftUnwrapped = true;
        lastSwitchT = elapsed;
        spawnMiniLidPop(gx, gy);
        boxGlowFlash = 0.85;
        playSfx("pop");
        spawnConfetti(gx, gy, 78, 520);
        spawnSpark(gx, gy, 26);
      } else {
        if (gid === "date") drawGlowBeam(gx, gy + 10, 0.25 + 0.14 * Math.sin(elapsed * 3.8), 165, 230);
        if (spawnGrabbed) {
          drawTensionLine(ax, ay, gx, gy, ratio);
          drawGlowBeam(gx, gy, 0.55 * ratio, 120, 190);
        }
        const sc = spawnGrabbed ? 1.08 + 0.1 * ratio : (hovered ? 1.06 : 1);
        const ang = sway + (spawnGrabbed ? Math.sin(elapsed * 34) * 9 * ratio : 0);
        drawSprite(sprites.boxBase, gx, gy + 18 * sc, 0.68 * sc, ang);
        drawSprite(sprites.boxLid, gx, gy - (72 + (spawnGrabbed ? 14 * sc : 0)) * sc, 0.68 * sc, ang);
        drawSprite(sprites.ribbon, gx, gy + 6 * sc, 0.65 * sc, ang);
        drawText(gid === "hat" ? "01" : (gid === "wand" ? "02" : "for you"), gx, gy + 135, 18);
        drawText("pinch & pull to open", W / 2, 1135, 19);
      }
    } else {
      if (gid === "voucher" && !giftUnwrapped) {
        giftUnwrapped = true;
        voucherEnteredAt = elapsed;
      }

      if (gid === "hat") {
        if (hatWorn) {
          hatNextTimer += dt;
          drawText("looks good on you", W / 2, 1090, 22);
          if (hatNextTimer >= 1.35) spawnNextGift();
        } else {
          const bob = Math.sin(elapsed * 2.5) * 8;
          if (grabPt) {
            const [px, py] = grabPt;
            if (!hatGrabbed && dist(px, py, hatPos[0], hatPos[1]) < 190) hatGrabbed = true;
            if (hatGrabbed) {
              hatPos = [px, py];
              // Auto-snap right when brought near your forehead — no finicky release!
              if (latestFace.detected && latestFace.forehead && dist(hatPos[0], hatPos[1], latestFace.forehead[0], latestFace.forehead[1]) < HAT_SNAP_RADIUS_PX) {
                hatGrabbed = false;
                hatWorn = true;
                playSfx("snap");
                spawnSpark(latestFace.forehead[0], latestFace.forehead[1], 24);
              }
            }
          } else if (hatGrabbed) {
            hatGrabbed = false;
            if (hatPos[1] < 540 || (latestFace.detected && latestFace.forehead && dist(hatPos[0], hatPos[1], latestFace.forehead[0], latestFace.forehead[1]) < HAT_SNAP_RADIUS_PX + 40)) {
              hatWorn = true;
              playSfx("snap");
              if (latestFace.forehead) spawnSpark(latestFace.forehead[0], latestFace.forehead[1], 24);
            }
          }
          if (!hatGrabbed) {
            hatPos[0] += (W / 2 - hatPos[0]) * Math.min(1, dt * 6);
            hatPos[1] += (820 + bob - hatPos[1]) * Math.min(1, dt * 6);
          }
          drawSprite(sprites.hat, hatPos[0], hatPos[1], hatGrabbed ? 0.62 : 0.56);
          drawText("drag onto your head", W / 2, 1090, 19);
        }
      } else if (gid === "wand") {
        if (idxPt) {
          const [ix, iy] = idxPt;
          if (iy < 1075) {
            // Handheld sparkler stick
            ctx.save();
            ctx.lineCap = "round";
            ctx.strokeStyle = "#2a2634";
            ctx.lineWidth = 9;
            ctx.beginPath(); ctx.moveTo(ix + 38, iy + 128); ctx.lineTo(ix, iy); ctx.stroke();
            ctx.strokeStyle = "#f5c85f";
            ctx.lineWidth = 3;
            ctx.beginPath(); ctx.moveTo(ix + 38, iy + 128); ctx.lineTo(ix, iy); ctx.stroke();
            ctx.restore();

            sparklerPts.push([ix, iy, elapsed]);
            if (sparklerPts.length > SPARKLER_MAX_PTS) sparklerPts.shift();
            spawnSpark(ix, iy, 4);
            if (elapsed - lastSparkSfx > 0.36) { lastSparkSfx = elapsed; playSfx("sparkle", 0.18); }

            const fl = 0.85 + 0.3 * Math.sin(elapsed * 42) + (Math.random() - 0.5) * 0.22;
            ctx.save();
            const rad = ctx.createRadialGradient(ix, iy, 2, ix, iy, 44 * fl);
            rad.addColorStop(0, "rgba(255,255,255,1)");
            rad.addColorStop(0.25, "rgba(255,225,130,0.85)");
            rad.addColorStop(1, "rgba(255,150,40,0)");
            ctx.fillStyle = rad;
            ctx.beginPath(); ctx.arc(ix, iy, 44 * fl, 0, Math.PI * 2); ctx.fill();
            for (let k = 0; k < 8; k++) {
              const ang = elapsed * 2.4 + k * (Math.PI / 4);
              const len = (k % 2 === 0 ? 52 : 30) * fl;
              ctx.strokeStyle = "rgba(255,235,175,0.82)";
              ctx.lineWidth = k % 2 === 0 ? 2.5 : 1.5;
              ctx.beginPath(); ctx.moveTo(ix, iy); ctx.lineTo(ix + Math.cos(ang) * len, iy + Math.sin(ang) * len); ctx.stroke();
            }
            ctx.restore();
          }
        }
        drawText("draw with your finger", W / 2, 1072, 19);
      } else if (gid === "voucher") {
        drawVoucherUnderlay();
        if (idxPt) scratchAt(idxPt[0], idxPt[1]);
        else lastScratchPt = null;
        ctx.drawImage(foilCanvas, VOUCHER_CX - VOUCHER_W / 2, VOUCHER_CY - VOUCHER_H / 2);
        const pct = Math.round(voucherPct * 100);
        drawText(pct < 45 ? "scratch to reveal" : `${pct}% revealed`, W / 2, 1068, 19);
      } else if (gid === "date") {
        drawDateInviteCard();
        noPos[0] += (noTarget[0] - noPos[0]) * Math.min(1, dt * 16);
        noPos[1] += (noTarget[1] - noPos[1]) * Math.min(1, dt * 16);
        if (latestHand.detected && latestHand.idx) {
          const [ix, iy] = latestHand.idx;
          if (dist(ix, iy, noPos[0], noPos[1]) < NO_REPEL_RADIUS && elapsed - noLastDodge > 0.16) {
            dodgeNoButton(ix, iy);
          }
          if (dist(ix, iy, yesPos[0], yesPos[1]) < 68) {
            playSfx("confirm");
            spawnConfetti(W / 2, 780, 165, 640);
            state = "CONFIRMED";
            stateTime = 0;
          }
        }
        drawPill("Yes", yesPos[0], yesPos[1], 164, 60, "#ba303c", "rgba(255,220,220,0.45)", "#fffaf4", 24);
        drawPill("No", noPos[0], noPos[1], 142, 60, "rgba(236,228,218,0.92)", "rgba(180,168,156,0.6)", "#443834", 22);
      }

      if (gid === "wand" || gid === "voucher") {
        const nx = W / 2, ny = 1135;
        drawPill("next →", nx, ny, 156, 48, "rgba(255,250,244,0.88)", "rgba(210,195,175,0.55)", "#2a201c", 19);
        const probe = grabPt || (latestHand.detected ? latestHand.idx : null);
        const safeAfter = gid === "voucher" ? (elapsed - voucherEnteredAt) > 0.9 : true;
        if (safeAfter && probe && elapsed - lastSwitchT > 0.7 && Math.abs(probe[0] - nx) < 86 && Math.abs(probe[1] - ny) < 30) {
          lastSwitchT = elapsed;
          spawnNextGift();
        }
      }
    }
  } else if (state === "CONFIRMED") {
    if (Math.floor((stateTime - dt) / 2.8) !== Math.floor(stateTime / 2.8)) {
      spawnConfetti(180 + Math.random() * 360, 680, 48, 460);
    }
    drawConfirmedTicket(1 + 0.025 * Math.sin(elapsed * 4.5));
    drawPill("replay", replayPillPos[0], replayPillPos[1], 148, 46, "rgba(255,250,244,0.88)", "rgba(210,195,175,0.55)", "#2a201c", 18);
  }

  // Decay & draw flying main lid + mini lids + glow flash
  boxRecoil = Math.max(0, boxRecoil - dt * 3.8);
  boxGlowFlash = Math.max(0, boxGlowFlash - dt * 1.4);
  if (lidPopped && lidOpacity > 0.02) {
    lidPos[0] += lidVel[0] * dt;
    lidPos[1] += lidVel[1] * dt;
    lidVel[1] += 940 * dt;
    lidAngle += lidSpin * dt;
    lidOpacity = Math.max(0, lidOpacity - dt * 1.05);
    drawSprite(sprites.boxLid, lidPos[0], lidPos[1], 1, lidAngle, lidOpacity);
  }
  flyingMiniLids = flyingMiniLids.filter((lid) => {
    lid.x += lid.vx * dt;
    lid.y += lid.vy * dt;
    lid.vy += 1020 * dt;
    lid.angle += lid.spin * dt;
    lid.opacity -= dt * 1.45;
    if (lid.opacity <= 0.02) return false;
    drawSprite(sprites.boxLid, lid.x, lid.y, lid.scale, lid.angle, lid.opacity);
    return true;
  });
  if (boxGlowFlash > 0.02) drawGlowBeam(BOX_CX, BOX_CY - 10, boxGlowFlash, 260, 440);

  renderSparklerTrail();
  updateAndDrawParticles(dt);
  drawLandmarksOverlay();

  // Minimal fingertip cursor
  if (latestHand.detected) {
    const inWand = state === "EXPLORE" && giftUnwrapped && GIFT_SEQ[giftIndex] === "wand";
    if (latestHand.idx && !inWand) {
      ctx.save();
      ctx.strokeStyle = "rgba(255,250,242,0.85)";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(latestHand.idx[0], latestHand.idx[1], 8, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
    }
    if (latestHand.pinch && latestHand.isPinching) {
      ctx.save();
      ctx.strokeStyle = "rgba(235,248,240,0.9)";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(latestHand.pinch[0], latestHand.pinch[1], 14, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
    }
  }

  // Minimal floating header
  drawText("Secret Santa", W / 2, 48, 26, "#fffaf4", 600);
}

// ---- Pointer / Touch Support ----
function canvasPointFromEvent(e) {
  const rect = canvas.getBoundingClientRect();
  return [((e.clientX - rect.left) / rect.width) * W, ((e.clientY - rect.top) / rect.height) * H];
}

canvas.addEventListener("pointerdown", (e) => {
  pointerDown = true;
  const [x, y] = canvasPointFromEvent(e);
  pointerPt = [x, y];

  if (state === "CONFIRMED") {
    if (Math.abs(x - replayPillPos[0]) < 84 && Math.abs(y - replayPillPos[1]) < 30) {
      resetApp();
    }
    return;
  }

  if (state === "EXPLORE" && giftUnwrapped) {
    const gid = GIFT_SEQ[giftIndex];
    if ((gid === "wand" || gid === "voucher") && Math.abs(x - W / 2) < 86 && Math.abs(y - 1135) < 30) {
      lastSwitchT = elapsed;
      spawnNextGift();
    } else if (gid === "date") {
      if (dist(x, y, noPos[0], noPos[1]) < 95) {
        dodgeNoButton(x, y);
      } else if (dist(x, y, yesPos[0], yesPos[1]) < 88) {
        playSfx("confirm");
        spawnConfetti(W / 2, 780, 165, 640);
        state = "CONFIRMED";
        stateTime = 0;
      }
    }
  }
});

canvas.addEventListener("pointermove", (e) => {
  const pt = canvasPointFromEvent(e);
  pointerPt = pt;
  if (state === "EXPLORE" && giftUnwrapped && GIFT_SEQ[giftIndex] === "date") {
    if (dist(pt[0], pt[1], noPos[0], noPos[1]) < NO_REPEL_RADIUS && elapsed - noLastDodge > 0.16) {
      dodgeNoButton(pt[0], pt[1]);
    }
  }
});

window.addEventListener("pointerup", () => {
  pointerDown = false;
  lastScratchPt = null;
});
window.addEventListener("pointercancel", () => {
  pointerDown = false;
  lastScratchPt = null;
});

// ---- Controls & Hotkeys ----
document.getElementById("btn-landmarks").onclick = () => (showLandmarks = !showLandmarks);
document.getElementById("btn-clear").onclick = () => (sparklerPts = []);
document.getElementById("btn-skip").onclick = advanceState;
document.getElementById("btn-reset").onclick = resetApp;
const muteBtn = document.getElementById("btn-mute");
if (muteBtn) {
  muteBtn.onclick = () => {
    audioMuted = !audioMuted;
    muteBtn.textContent = audioMuted ? "♪×" : "♪";
  };
}

window.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (k === "l") showLandmarks = !showLandmarks;
  else if (k === "c") sparklerPts = [];
  else if (k === "r") resetApp();
  else if (k === "m" && muteBtn) muteBtn.click();
  else if (e.code === "Space") { e.preventDefault(); advanceState(); }
});

// ---- Boot ----
async function createLandmarkers(vision, delegate) {
  return Promise.all([
    FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate,
      },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
    }),
    HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate,
      },
      runningMode: "VIDEO",
      numHands: 1,
    }),
  ]);
}

async function start() {
  startBtn.disabled = true;
  statusMsg.textContent = "Loading assets...";
  try {
    // Unlock audio strictly inside the click gesture for iOS Safari
    const audioInitPromise = initAudio();

    const [boxBase, boxLid, ribbon, hat, padlock, foil] = await Promise.all([
      loadImage("assets/box_base.png"),
      loadImage("assets/box_lid.png"),
      loadImage("assets/ribbon.png"),
      loadImage("assets/santa_hat.png"),
      loadImage("assets/padlock.png"),
      loadImage("assets/voucher_foil.png"),
    ]);
    sprites = { boxBase, boxLid, ribbon, hat, padlock, foil };
    resetFoil();

    statusMsg.textContent = "Starting camera...";
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Camera access requires HTTPS or localhost.");
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    statusMsg.textContent = "Loading face & hand tracking...";
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    try {
      [faceLandmarker, handLandmarker] = await createLandmarkers(vision, "GPU");
    } catch {
      statusMsg.textContent = "Switching to compatibility mode...";
      [faceLandmarker, handLandmarker] = await createLandmarkers(vision, "CPU");
    }

    await audioInitPromise;

    startOverlay.classList.add("hidden");
    lastFrameT = performance.now();
    if (!rafId) rafId = requestAnimationFrame(tick);
  } catch (err) {
    console.error(err);
    statusMsg.textContent = err.name === "NotAllowedError"
      ? "Camera permission denied. Please allow camera access and try again."
      : `Could not start: ${err.message || err}`;
    startBtn.disabled = false;
  }
}

startBtn.addEventListener("click", start);
