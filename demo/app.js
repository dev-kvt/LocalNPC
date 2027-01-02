// LocalNPC — 2D Top-Down Roguelike Tavern/Dungeon Demo + Local ONNX Engine
import { LocalNPC } from "./localnpc.js";

const TILE_SIZE = 40;
const GRID_W = 16;
const GRID_H = 12;
const MAX_NEW_TOKENS = 64;
const CONTEXT_WINDOW = 256;

// Tile legend:
// '#' = wall, '.' = stone floor, 'W' = wood floor, 'B' = bar counter,
// 'G' = dungeon gate, 'H' = hearth/torch, 'R' = weapon rack
const MAP_ROWS = [
  "######..H.######",
  "#WWWW#....#....#",
  "#W..W......R...#",
  "#W..B..........#",
  "#W..B..........G",
  "#W..B..........G",
  "#WWWW..........#",
  "#..............#",
  "#..............#",
  "#..H........#..#",
  "#...........#..#",
  "################",
];

// 5 Interactive Entities
const ENTITIES = [
  {
    id: "gate-guard",
    name: "Gate Guard",
    type: "npc",
    defaultMood: "grumpy",
    tx: 13,
    ty: 5,
    color: "#7c8ea6",
    accent: "#b8c7d9",
    badge: "GUARD",
  },
  {
    id: "tavern-keeper",
    name: "Tavern Keeper",
    type: "npc",
    defaultMood: "friendly",
    tx: 2,
    ty: 4,
    color: "#c88a4b",
    accent: "#f0c987",
    badge: "BARK",
  },
  {
    id: "hooded-stranger",
    name: "Hooded Stranger",
    type: "npc",
    defaultMood: "mysterious",
    tx: 14,
    ty: 10,
    color: "#6b5b95",
    accent: "#a99bd4",
    badge: "STRANGER",
  },
  {
    id: "loot-chest",
    name: "Iron Loot Chest",
    type: "item",
    defaultMood: "cursed",
    tx: 12,
    ty: 2,
    color: "#6f7785",
    accent: "#c99a49",
    badge: "CHEST",
  },
  {
    id: "ancient-obelisk",
    name: "Ancient Obelisk",
    type: "lore",
    defaultMood: "mysterious",
    tx: 7,
    ty: 1,
    color: "#4a5c73",
    accent: "#7fb8e6",
    badge: "OBELISK",
  },
];

const MOOD_PARTICLE_COLORS = {
  cursed: "#e0485e",
  heroic: "#f2b844",
  mysterious: "#6bb8ff",
  friendly: "#4ade80",
  grumpy: "#c2925b",
};

const engine = {
  npc: null,
  abortController: null,
  ready: false,
  generating: false,
  runToken: 0,
  moodOverride: "auto",
  temp: 0.65,
  topK: 30,
  repPenalty: 1.15,
  bestOf: 1,
  seed: "",
  prefix: "",
  boostWords: "",
  banWords: "",
};

const game = {
  player: { x: 7.5, y: 7.5, facing: "up", moving: false },
  keys: new Set(),
  path: [],
  activeEntity: null,
  nearestEntity: null,
  chestOpenUntil: 0,
  walkRings: [],
};

const canvas = document.getElementById("game-canvas");
const ctx = canvas.getContext("2d");
ctx.imageSmoothingEnabled = false;

// Offscreen lighting canvas for multi-source additive light pools
const lightCanvas = document.createElement("canvas");
lightCanvas.width = canvas.width;
lightCanvas.height = canvas.height;
const lightCtx = lightCanvas.getContext("2d");

const dom = {
  status: document.getElementById("model-status"),
  moodGrid: document.getElementById("mood-grid"),
  tempSlider: document.getElementById("temp-slider"),
  tempVal: document.getElementById("temp-val"),
  topkSlider: document.getElementById("topk-slider"),
  topkVal: document.getElementById("topk-val"),
  repSlider: document.getElementById("rep-slider"),
  repVal: document.getElementById("rep-val"),
  bestofSlider: document.getElementById("bestof-slider"),
  bestofVal: document.getElementById("bestof-val"),
  seedInput: document.getElementById("seed-input"),
  prefixInput: document.getElementById("prefix-input"),
  boostInput: document.getElementById("boost-input"),
  banInput: document.getElementById("ban-input"),
  telPrompt: document.getElementById("tel-prompt"),
  telSpeed: document.getElementById("tel-speed"),
  telTokens: document.getElementById("tel-tokens"),
  telLatency: document.getElementById("tel-latency"),
  telStop: document.getElementById("tel-stop"),
  telLoad: document.getElementById("tel-load"),
  telScore: document.getElementById("tel-score"),
  tokenStream: document.getElementById("token-stream"),
  streamCount: document.getElementById("stream-count"),
  dlg: document.getElementById("overlay-dialogue"),
  dlgName: document.getElementById("dlg-name"),
  dlgMood: document.getElementById("dlg-mood"),
  dlgText: document.getElementById("dlg-text"),
  dlgReroll: document.getElementById("dlg-reroll"),
  dlgClose: document.getElementById("dlg-close"),
  tip: document.getElementById("overlay-tooltip"),
  tipName: document.getElementById("tip-name"),
  tipMood: document.getElementById("tip-mood"),
  tipText: document.getElementById("tip-text"),
  tipReroll: document.getElementById("tip-reroll"),
  tipClose: document.getElementById("tip-close"),
  codex: document.getElementById("overlay-codex"),
  codexName: document.getElementById("codex-name"),
  codexMood: document.getElementById("codex-mood"),
  codexText: document.getElementById("codex-text"),
  codexReroll: document.getElementById("codex-reroll"),
  codexClose: document.getElementById("codex-close"),
};

// ---------------------------------------------------------------------------
// 1. UI Status & Overlays
// ---------------------------------------------------------------------------

function setEngineStatus(label, cls) {
  dom.status.textContent = label;
  dom.status.className = `status-badge ${cls}`;
}

function hideAllOverlays() {
  dom.dlg.classList.add("hidden");
  dom.tip.classList.add("hidden");
  dom.codex.classList.add("hidden");
}

function closeInteraction() {
  engine.runToken++;
  if (engine.abortController) {
    engine.abortController.abort();
    engine.abortController = null;
  }
  engine.generating = false;
  game.activeEntity = null;
  hideAllOverlays();
  if (engine.ready) setEngineStatus("READY", "ready");
}

function getEffectiveMood(entity) {
  return engine.moodOverride === "auto" ? entity.defaultMood : engine.moodOverride;
}

function getTargetTextElement(entity, mood) {
  hideAllOverlays();
  if (entity.type === "npc") {
    dom.dlgName.textContent = entity.name;
    dom.dlgMood.textContent = mood;
    dom.dlgText.textContent = "";
    dom.dlg.classList.remove("hidden");
    return dom.dlgText;
  }
  if (entity.type === "item") {
    dom.tipName.textContent = entity.name;
    dom.tipMood.textContent = mood;
    dom.tip.setAttribute("data-mood", mood);
    dom.tipText.textContent = "";
    dom.tip.classList.remove("hidden");
    return dom.tipText;
  }
  dom.codexName.textContent = `${entity.name} // Inscription`;
  dom.codexMood.textContent = mood;
  dom.codexText.textContent = "";
  dom.codex.classList.remove("hidden");
  return dom.codexText;
}

function appendStreamToken(tokenId, tokenText, isEnd = false) {
  const chip = document.createElement("span");
  chip.className = isEnd ? "tok-chip tok-end" : "tok-chip";

  const idSpan = document.createElement("span");
  idSpan.className = "tok-id";
  idSpan.textContent = String(tokenId);
  chip.appendChild(idSpan);

  const label = isEnd ? "<|end|>" : tokenText.replace(/\n/g, "↵");
  chip.appendChild(document.createTextNode(label));

  dom.tokenStream.appendChild(chip);
  dom.tokenStream.scrollTop = dom.tokenStream.scrollHeight;
}

async function interactWithEntity(entity) {
  game.activeEntity = entity;
  game.path = [];
  const mood = getEffectiveMood(entity);
  const textEl = getTargetTextElement(entity, mood);
  const prefix = engine.prefix.trim();
  const prompt = `<|type:${entity.type}|> <|mood:${mood}|>${prefix ? ` ${prefix}` : ""}`;

  if (entity.id === "loot-chest") {
    game.chestOpenUntil = performance.now() + 2600;
    spawnChestBurst(entity, mood);
  }

  dom.telPrompt.textContent = prompt;
  dom.telScore.textContent = engine.bestOf > 1 ? `0/${engine.bestOf}` : "--";
  dom.tokenStream.innerHTML = "";
  dom.streamCount.textContent = "0 tok";

  if (!engine.ready || !engine.npc) {
    textEl.textContent = "Model still loading...";
    return;
  }

  if (engine.abortController) {
    engine.abortController.abort();
  }
  const abortController = new AbortController();
  engine.abortController = abortController;

  const token = ++engine.runToken;
  engine.generating = true;
  setEngineStatus("GENERATING", "busy");
  if (engine.bestOf > 1) {
    textEl.textContent = `Scoring ${engine.bestOf} candidates...`;
  }

  const t0 = performance.now();
  try {
    const result = await engine.npc.generate({
      type: entity.type,
      mood,
      prefix,
      temperature: engine.temp,
      topK: engine.topK,
      repetitionPenalty: engine.repPenalty,
      bestOf: engine.bestOf,
      seed: engine.seed.trim() || null,
      boostWords: engine.boostWords,
      banWords: engine.banWords,
      maxNewTokens: MAX_NEW_TOKENS,
      contextWindow: CONTEXT_WINDOW,
      signal: abortController.signal,
      onToken: ({ tokenId, tokenText, text, isEnd, tokens }) => {
        if (engine.runToken !== token) return;
        appendStreamToken(tokenId, tokenText, isEnd);
        if (isEnd) return;
        dom.streamCount.textContent = `${tokens.length} tok`;
        textEl.textContent = text;
        const elapsed = performance.now() - t0;
        dom.telSpeed.textContent = `${(elapsed / Math.max(1, tokens.length)).toFixed(1)} ms/tok`;
        dom.telTokens.textContent = String(tokens.length);
        dom.telLatency.textContent = `${elapsed.toFixed(0)} ms`;
        dom.telStop.textContent = "RUN";
      },
    });

    if (engine.runToken !== token) return;
    textEl.textContent = result.text;
    dom.telSpeed.textContent = `${result.msPerTok.toFixed(1)} ms/tok`;
    dom.telTokens.textContent = String(result.tokens.length);
    dom.telLatency.textContent = `${result.elapsedMs.toFixed(0)} ms`;
    dom.telStop.textContent = result.stopped ? "END" : "MAX";
    const seedLabel = result.seed != null ? `#${result.seed % 10000}` : "rnd";
    dom.telScore.textContent = `${result.score.toFixed(1)} (${seedLabel})`;
  } catch (err) {
    console.error("Inference error:", err);
    textEl.textContent = `Error: ${err.message}`;
    setEngineStatus("ERROR", "error");
    return;
  } finally {
    if (engine.runToken === token) {
      engine.generating = false;
      setEngineStatus("READY", "ready");
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Ambient Particles (Embers, Dust Motes, Obelisk Runes, Chest Burst)
// ---------------------------------------------------------------------------

const HEARTH_TILES = [];
for (let ty = 0; ty < GRID_H; ty++) {
  for (let tx = 0; tx < GRID_W; tx++) {
    if (MAP_ROWS[ty][tx] === "H") HEARTH_TILES.push({ tx, ty });
  }
}

const embers = Array.from({ length: 16 }, (_, i) => {
  const h = HEARTH_TILES[i % HEARTH_TILES.length];
  return {
    homeX: h.tx * TILE_SIZE + 20,
    homeY: h.ty * TILE_SIZE + 18,
    x: h.tx * TILE_SIZE + 20 + (Math.random() - 0.5) * 14,
    y: h.ty * TILE_SIZE + 18 - Math.random() * 26,
    vy: 14 + Math.random() * 18,
    vx: (Math.random() - 0.5) * 10,
    life: Math.random(),
    size: Math.random() > 0.4 ? 2 : 1,
  };
});

const dustMotes = Array.from({ length: 15 }, () => ({
  x: 40 + Math.random() * (canvas.width - 80),
  y: 40 + Math.random() * (canvas.height - 80),
  vx: (Math.random() - 0.5) * 7,
  vy: -3 - Math.random() * 5,
  phase: Math.random() * Math.PI * 2,
}));

const obeliskMotes = Array.from({ length: 8 }, () => ({
  x: 7 * TILE_SIZE + 10 + Math.random() * 20,
  y: 1 * TILE_SIZE + 28 - Math.random() * 22,
  vy: 10 + Math.random() * 12,
  life: Math.random(),
}));

const burstParticles = [];

function spawnChestBurst(entity, mood) {
  const cx = entity.tx * TILE_SIZE + 20;
  const cy = entity.ty * TILE_SIZE + 16;
  const col = MOOD_PARTICLE_COLORS[mood] || "#f2b844";
  for (let i = 0; i < 16; i++) {
    const ang = (Math.PI * 2 * i) / 16 + (Math.random() - 0.5) * 0.3;
    const spd = 28 + Math.random() * 44;
    burstParticles.push({
      x: cx,
      y: cy,
      vx: Math.cos(ang) * spd,
      vy: Math.sin(ang) * spd - 14,
      life: 1.0,
      color: col,
    });
  }
}

function updateParticles(dt) {
  for (const em of embers) {
    em.life += dt * 0.85;
    em.x += em.vx * dt + Math.sin(em.life * 8) * 6 * dt;
    em.y -= em.vy * dt;
    if (em.life >= 1) {
      em.life = 0;
      em.x = em.homeX + (Math.random() - 0.5) * 14;
      em.y = em.homeY + (Math.random() - 0.5) * 6;
    }
  }

  for (const dm of dustMotes) {
    dm.x += (dm.vx + Math.sin(performance.now() * 0.001 + dm.phase) * 3) * dt;
    dm.y += dm.vy * dt;
    if (dm.y < 32) dm.y = canvas.height - 36;
    if (dm.x < 32) dm.x = canvas.width - 36;
    if (dm.x > canvas.width - 32) dm.x = 36;
  }

  for (const om of obeliskMotes) {
    om.life += dt * 0.65;
    om.y -= om.vy * dt;
    if (om.life >= 1) {
      om.life = 0;
      om.x = 7 * TILE_SIZE + 9 + Math.random() * 22;
      om.y = 1 * TILE_SIZE + 30;
    }
  }

  for (let i = burstParticles.length - 1; i >= 0; i--) {
    const p = burstParticles[i];
    p.x += p.vx * dt;
    p.y += p.vy * dt;
    p.vy += 45 * dt;
    p.life -= dt * 1.4;
    if (p.life <= 0) burstParticles.splice(i, 1);
  }

  for (let i = game.walkRings.length - 1; i >= 0; i--) {
    game.walkRings[i].life -= dt * 2.2;
    if (game.walkRings[i].life <= 0) game.walkRings.splice(i, 1);
  }
}

// ---------------------------------------------------------------------------
// 4. Grid, Pathfinding & Procedural Pixel-Art Rendering
// ---------------------------------------------------------------------------

function tileAt(tx, ty) {
  if (tx < 0 || ty < 0 || tx >= GRID_W || ty >= GRID_H) return "#";
  return MAP_ROWS[ty][tx];
}

function isTileBlocked(tx, ty) {
  const t = tileAt(tx, ty);
  if (t === "#" || t === "B" || t === "G" || t === "H" || t === "R") return true;
  return ENTITIES.some((e) => e.tx === tx && e.ty === ty);
}

function canStandAt(px, py) {
  const r = 0.28;
  const corners = [
    [px - r, py - r],
    [px + r, py - r],
    [px - r, py + r],
    [px + r, py + r],
  ];
  return corners.every(([cx, cy]) => !isTileBlocked(Math.floor(cx), Math.floor(cy)));
}

function findPath(startTx, startTy, goalTx, goalTy) {
  if (startTx === goalTx && startTy === goalTy) return [];
  if (isTileBlocked(goalTx, goalTy)) return [];

  const queue = [[startTx, startTy]];
  const cameFrom = new Map();
  const key = (x, y) => `${x},${y}`;
  cameFrom.set(key(startTx, startTy), null);

  const dirs = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ];

  while (queue.length > 0) {
    const [cx, cy] = queue.shift();
    if (cx === goalTx && cy === goalTy) {
      const path = [];
      let cur = [goalTx, goalTy];
      while (cur && !(cur[0] === startTx && cur[1] === startTy)) {
        path.push({ x: cur[0] + 0.5, y: cur[1] + 0.5 });
        cur = cameFrom.get(key(cur[0], cur[1]));
      }
      return path.reverse();
    }

    for (const [dx, dy] of dirs) {
      const nx = cx + dx;
      const ny = cy + dy;
      const nk = key(nx, ny);
      if (nx < 0 || ny < 0 || nx >= GRID_W || ny >= GRID_H) continue;
      if (cameFrom.has(nk) || isTileBlocked(nx, ny)) continue;
      cameFrom.set(nk, [cx, cy]);
      queue.push([nx, ny]);
    }
  }
  return [];
}

function updatePlayer(dt) {
  let vx = 0;
  let vy = 0;
  if (game.keys.has("KeyW") || game.keys.has("ArrowUp")) vy -= 1;
  if (game.keys.has("KeyS") || game.keys.has("ArrowDown")) vy += 1;
  if (game.keys.has("KeyA") || game.keys.has("ArrowLeft")) vx -= 1;
  if (game.keys.has("KeyD") || game.keys.has("ArrowRight")) vx += 1;

  const speed = 4.6;

  if (vx !== 0 || vy !== 0) {
    game.path = [];
    const len = Math.hypot(vx, vy);
    vx /= len;
    vy /= len;
    if (Math.abs(vx) > Math.abs(vy)) {
      game.player.facing = vx > 0 ? "right" : "left";
    } else {
      game.player.facing = vy > 0 ? "down" : "up";
    }
    const nx = game.player.x + vx * speed * dt;
    const ny = game.player.y + vy * speed * dt;
    if (canStandAt(nx, game.player.y)) game.player.x = nx;
    if (canStandAt(game.player.x, ny)) game.player.y = ny;
    game.player.moving = true;
  } else if (game.path.length > 0) {
    const target = game.path[0];
    const dx = target.x - game.player.x;
    const dy = target.y - game.player.y;
    const dist = Math.hypot(dx, dy);
    if (dist < 0.08) {
      game.player.x = target.x;
      game.player.y = target.y;
      game.path.shift();
    } else {
      if (Math.abs(dx) > Math.abs(dy)) {
        game.player.facing = dx > 0 ? "right" : "left";
      } else {
        game.player.facing = dy > 0 ? "down" : "up";
      }
      const step = Math.min(dist, speed * dt);
      game.player.x += (dx / dist) * step;
      game.player.y += (dy / dist) * step;
    }
    game.player.moving = game.path.length > 0;
  } else {
    game.player.moving = false;
  }

  let best = null;
  let bestDist = Infinity;
  for (const e of ENTITIES) {
    const d = Math.hypot(game.player.x - (e.tx + 0.5), game.player.y - (e.ty + 0.5));
    if (d <= 1.5 && d < bestDist) {
      best = e;
      bestDist = d;
    }
  }
  game.nearestEntity = best;
}

// Deterministic tile hash (0..1)
function tileHash(tx, ty, salt = 0) {
  const n = Math.sin(tx * 127.1 + ty * 311.7 + salt * 74.7) * 43758.5453;
  return n - Math.floor(n);
}

const SLATE_TONES = ["#877b6f", "#918578", "#7d7166", "#998c7e"];

// Integer pixel helper on a 2px grid inside a 40x40 tile
function px(originX, originY, gx, gy, gw, gh, color) {
  ctx.fillStyle = color;
  ctx.fillRect(Math.round(originX + gx * 2), Math.round(originY + gy * 2), gw * 2, gh * 2);
}

function drawTile(tx, ty, ch, time) {
  const x = tx * TILE_SIZE;
  const y = ty * TILE_SIZE;
  const h = tileHash(tx, ty);

  // 1. Lighter warm sandstone/flagstone or oak wood floor without harsh grid lines
  if (ch === "W" || ch === "B") {
    const plankTone = h > 0.5 ? "#9c6b44" : "#8f613c";
    ctx.fillStyle = plankTone;
    ctx.fillRect(x, y, TILE_SIZE, TILE_SIZE);
    // Subtle wood plank seams
    ctx.fillStyle = "#70482a";
    ctx.fillRect(x, y + 10, TILE_SIZE, 1);
    ctx.fillRect(x, y + 24, TILE_SIZE, 1);
    ctx.fillRect(x + (tx % 2 === 0 ? 14 : 26), y, 1, 10);
    ctx.fillRect(x + (ty % 2 === 0 ? 22 : 8), y + 24, 1, 16);
  } else {
    const tone = SLATE_TONES[Math.floor(h * SLATE_TONES.length)];
    ctx.fillStyle = tone;
    ctx.fillRect(x, y, TILE_SIZE, TILE_SIZE);
    // Subtle mortar / stone block variation
    ctx.fillStyle = "rgba(66, 52, 42, 0.25)";
    ctx.fillRect(x, y + 20, TILE_SIZE, 1);
    ctx.fillRect(x + ((tx + ty) % 2 === 0 ? 20 : 12), y, 1, 20);
    // Occasional floor crack
    if (tileHash(tx, ty, 3) > 0.84) {
      ctx.fillStyle = "rgba(56, 44, 36, 0.35)";
      ctx.fillRect(x + 10, y + 8, 6, 2);
      ctx.fillRect(x + 14, y + 10, 4, 2);
      ctx.fillRect(x + 16, y + 12, 2, 4);
    }
  }

  // Worn sunset-terracotta tavern rug in center-left floor area (tx 6..9, ty 4..6)
  if (ch === "." && tx >= 6 && tx <= 9 && ty >= 4 && ty <= 6) {
    const rx = tx === 6 ? x + 4 : x;
    const rw = tx === 6 || tx === 9 ? TILE_SIZE - 4 : TILE_SIZE;
    const ry = ty === 4 ? y + 4 : y;
    const rh = ty === 4 || ty === 6 ? TILE_SIZE - 4 : TILE_SIZE;
    ctx.fillStyle = "#8a3c3a";
    ctx.fillRect(rx, ry, rw, rh);
    ctx.fillStyle = "#a64d47";
    ctx.fillRect(rx + 2, ry + 2, rw - 4, rh - 4);
    if (tx === 6) ctx.fillRect(x + 2, ry, 2, rh);
    if (tx === 9) ctx.fillRect(x + TILE_SIZE - 4, ry, 2, rh);
  }

  if (ch === "#") {
    // Warm sandstone / terracotta brick wall
    ctx.fillStyle = "#5c4a43";
    ctx.fillRect(x, y, TILE_SIZE, TILE_SIZE);
    ctx.fillStyle = "#725c53";
    ctx.fillRect(x + 2, y + 2, TILE_SIZE - 4, 15);
    ctx.fillRect(x + 2, y + 21, 17, 16);
    ctx.fillRect(x + 21, y + 21, 17, 16);
    ctx.fillStyle = "#42332d";
    ctx.fillRect(x, y + 18, TILE_SIZE, 2);
    ctx.fillRect(x + 19, y + 18, 2, 22);
    ctx.fillRect(x, y + 38, TILE_SIZE, 2);
  } else if (ch === "B") {
    // Wooden bar counter + bottles/mug
    ctx.fillStyle = "#613d24";
    ctx.fillRect(x + 4, y + 2, TILE_SIZE - 8, TILE_SIZE - 4);
    ctx.fillStyle = "#8a5b38";
    ctx.fillRect(x + 6, y + 4, TILE_SIZE - 12, TILE_SIZE - 8);
    ctx.fillStyle = "#a87349";
    ctx.fillRect(x + 6, y + 4, TILE_SIZE - 12, 4);
    if (ty === 3) {
      px(x, y, 7, 5, 2, 4, "#3e8c60");
      px(x, y, 10, 6, 2, 3, "#b84f35");
    } else if (ty === 5) {
      px(x, y, 8, 8, 3, 3, "#deb05b");
      px(x, y, 8, 7, 3, 1, "#f7f0df");
    }
  } else if (ch === "G") {
    // Iron-barred gate opening to evening sky
    ctx.fillStyle = "#6b4d57";
    ctx.fillRect(x, y, TILE_SIZE, TILE_SIZE);
    ctx.fillStyle = "#4d5563";
    for (let bx = 6; bx < TILE_SIZE; bx += 8) {
      ctx.fillRect(x + bx, y + 2, 4, TILE_SIZE - 4);
      ctx.fillStyle = "#7a8599";
      ctx.fillRect(x + bx, y + 2, 1, TILE_SIZE - 4);
      ctx.fillStyle = "#4d5563";
    }
    ctx.fillRect(x + 2, y + 10, TILE_SIZE - 4, 4);
    ctx.fillRect(x + 2, y + 26, TILE_SIZE - 4, 4);
  } else if (ch === "H") {
    // Flickering hearth / wall brazier
    ctx.fillStyle = "#544139";
    ctx.fillRect(x + 4, y + 4, TILE_SIZE - 8, TILE_SIZE - 8);
    ctx.fillStyle = "#362721";
    ctx.fillRect(x + 8, y + 8, TILE_SIZE - 16, TILE_SIZE - 16);
    const flicker = Math.sin(time * 0.015 + tx * 2.1) * 1.6 + Math.cos(time * 0.029) * 0.8;
    px(x, y, 7, 11, 6, 3, "#6b3e22");
    px(x, y, 8, 8 - Math.round(flicker * 0.5), 4, 4, "#f0782b");
    px(x, y, 9, 7 - Math.round(flicker * 0.5), 2, 3, "#ffd76e");
  } else if (ch === "R") {
    // Weapon rack beside chest
    ctx.fillStyle = "#5c3b25";
    ctx.fillRect(x + 6, y + 10, TILE_SIZE - 12, 22);
    ctx.fillStyle = "#7d5336";
    ctx.fillRect(x + 6, y + 10, TILE_SIZE - 12, 4);
    px(x, y, 5, 4, 1, 11, "#adb8c7");
    px(x, y, 9, 3, 2, 12, "#c8d2e0");
    px(x, y, 13, 5, 1, 10, "#939eb0");
  }
}

function drawWallAmbientOcclusion() {
  ctx.fillStyle = "rgba(42, 24, 16, 0.25)";
  for (let ty = 0; ty < GRID_H; ty++) {
    for (let tx = 0; tx < GRID_W; tx++) {
      const ch = tileAt(tx, ty);
      const x = tx * TILE_SIZE;
      const y = ty * TILE_SIZE;
      if (ch === "#" || ch === "B") {
        const below = tileAt(tx, ty + 1);
        if (below === "." || below === "W") {
          ctx.fillRect(x, y + TILE_SIZE, TILE_SIZE, 6);
        }
        const right = tileAt(tx + 1, ty);
        if (right === "." || right === "W") {
          ctx.fillRect(x + TILE_SIZE, y, 5, TILE_SIZE);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Procedural Pixel-Art Sprites
// ---------------------------------------------------------------------------

function drawEntityHighlight(x, y) {
  ctx.strokeStyle = "rgba(106, 169, 255, 0.85)";
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 3.5, y + 3.5, TILE_SIZE - 7, TILE_SIZE - 7);
}

function drawEntity(e, time) {
  const x = e.tx * TILE_SIZE;
  const y = e.ty * TILE_SIZE;
  const cx = x + TILE_SIZE / 2;
  const isNear = game.nearestEntity && game.nearestEntity.id === e.id;
  const isGeneratingThis = engine.generating && game.activeEntity && game.activeEntity.id === e.id;
  const bob = Math.round(Math.sin(time * 0.004 + e.tx) * 1.2);

  // Soft ground shadow
  ctx.fillStyle = "rgba(35, 22, 16, 0.32)";
  ctx.beginPath();
  ctx.ellipse(cx, y + 33, 12, 5, 0, 0, Math.PI * 2);
  ctx.fill();

  if (isNear) {
    drawEntityHighlight(x, y);
  }

  if (e.id === "loot-chest") {
    const isOpen = performance.now() < game.chestOpenUntil;
    // Iron Loot Chest: wood planks, iron bands, keyhole clasp
    px(x, y, 4, isOpen ? 5 : 7, 12, 3, "#6b4427"); // lid
    px(x, y, 4, 10, 12, 7, "#52321b"); // base
    px(x, y, 4, 9, 12, 1, isOpen ? "#141016" : "#2d333d"); // seam / gap
    // Iron bands
    px(x, y, 5, isOpen ? 5 : 7, 2, isOpen ? 12 : 10, "#757f8f");
    px(x, y, 13, isOpen ? 5 : 7, 2, isOpen ? 12 : 10, "#757f8f");
    // Keyhole clasp
    px(x, y, 9, 9, 2, 3, "#d4a44a");
    px(x, y, 9, 10, 2, 1, "#181410");
  } else if (e.id === "ancient-obelisk") {
    // Chiseled dark monolith with glowing etched runes
    const glowAlpha = isNear ? 0.95 : 0.55 + 0.3 * Math.sin(time * 0.005);
    px(x, y, 7, 2, 6, 2, "#354152");
    px(x, y, 6, 4, 8, 13, "#2a3342");
    px(x, y, 5, 16, 10, 2, "#1e2430");
    ctx.fillStyle = `rgba(110, 205, 255, ${glowAlpha})`;
    ctx.fillRect(x + 18, y + 12, 4, 4);
    ctx.fillRect(x + 16, y + 18, 8, 2);
    ctx.fillRect(x + 18, y + 22, 4, 6);
  } else if (e.id === "tavern-keeper") {
    const sy = y + bob;
    // Warm tunic + white apron + mug
    px(x, sy, 6, 9, 8, 7, "#a65432");
    px(x, sy, 7, 11, 6, 5, "#d8d2c5"); // apron
    px(x, sy, 7, 4, 6, 5, "#edc6a4"); // head
    px(x, sy, 7, 3, 6, 2, "#6e472b"); // hair
    px(x, sy, 14, 11, 3, 3, "#d4a656"); // mug
  } else if (e.id === "gate-guard") {
    const sy = y + bob;
    // Armored shoulders + steel helmet + halberd
    px(x, sy, 5, 9, 10, 7, "#586375");
    px(x, sy, 7, 9, 6, 6, "#7b889c");
    px(x, sy, 7, 4, 6, 5, "#93a0b5"); // helmet
    px(x, sy, 8, 6, 4, 2, "#1b2029"); // visor
    px(x, sy, 15, 2, 1, 15, "#6b4c32"); // halberd shaft
    px(x, sy, 14, 2, 3, 3, "#c4cedb"); // halberd blade
  } else if (e.id === "hooded-stranger") {
    const sy = y + bob;
    // Dark cloak + shadowed hood + glowing eyes
    px(x, sy, 5, 8, 10, 9, "#2d263d");
    px(x, sy, 6, 3, 8, 6, "#3b3252");
    px(x, sy, 7, 5, 6, 3, "#14101c");
    const eyeGlow = 0.65 + 0.35 * Math.sin(time * 0.006);
    ctx.fillStyle = `rgba(175, 145, 255, ${eyeGlow})`;
    ctx.fillRect(x + 16, sy + 12, 2, 2);
    ctx.fillRect(x + 22, sy + 12, 2, 2);
  }

  // Animated speech/rune indicator when actively generating for this entity
  if (isGeneratingThis) {
    const pulse = Math.floor((time / 220) % 3);
    const iy = y - 18;
    ctx.fillStyle = "#0c0e12";
    ctx.fillRect(cx - 14, iy, 28, 13);
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 1;
    ctx.strokeRect(cx - 13.5, iy + 0.5, 27, 12);
    for (let d = 0; d < 3; d++) {
      ctx.fillStyle = d === pulse ? "#fbbf24" : "#594822";
      ctx.fillRect(cx - 8 + d * 7, iy + 5, 3, 3);
    }
  } else if (isNear) {
    // Crisp floating [E] keycap badge
    const ky = y - 16 + Math.round(Math.sin(time * 0.007) * 1.5);
    ctx.fillStyle = "#0c0e12";
    ctx.fillRect(cx - 11, ky, 22, 15);
    ctx.strokeStyle = "#6aa9ff";
    ctx.lineWidth = 1;
    ctx.strokeRect(cx - 10.5, ky + 0.5, 21, 14);
    ctx.fillStyle = "#e6e8ec";
    ctx.font = "bold 10px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("E", cx, ky + 7.5);
  }
}

function drawPlayer(time) {
  const pxOrigin = Math.round(game.player.x * TILE_SIZE - 20);
  const pyOrigin = Math.round(game.player.y * TILE_SIZE - 20);
  const bob = game.player.moving
    ? Math.round(Math.sin(time * 0.022) * 1.5)
    : Math.round(Math.sin(time * 0.005) * 1);

  // Soft ground shadow
  ctx.fillStyle = "rgba(35, 22, 16, 0.32)";
  ctx.beginPath();
  ctx.ellipse(pxOrigin + 20, pyOrigin + 33, 10, 4.5, 0, 0, Math.PI * 2);
  ctx.fill();

  const sy = pyOrigin + bob;
  // Cloaked adventurer: tunic, cloak, hood/hair, tiny lantern/sword hilt
  px(pxOrigin, sy, 6, 9, 8, 7, "#2c5ea8"); // cloak & tunic
  px(pxOrigin, sy, 7, 10, 6, 5, "#3b7ad9");
  px(pxOrigin, sy, 7, 4, 6, 5, "#f0cfb0"); // face/head
  px(pxOrigin, sy, 7, 3, 6, 2, "#593b28"); // hair/hood
  px(pxOrigin, sy, 8, 15, 2, 2, "#242833"); // boots
  px(pxOrigin, sy, 10, 15, 2, 2, "#242833");

  // Tiny sword hilt or lantern based on facing
  if (game.player.facing === "left") {
    px(pxOrigin, sy, 4, 10, 2, 4, "#c9d2de");
    px(pxOrigin, sy, 14, 11, 2, 3, "#fbbf24"); // lantern
  } else {
    px(pxOrigin, sy, 14, 10, 2, 4, "#c9d2de");
    px(pxOrigin, sy, 4, 11, 2, 3, "#fbbf24"); // lantern
  }
}

// ---------------------------------------------------------------------------
// 6. Multi-Source Lighting Layer & Room Vignette
// ---------------------------------------------------------------------------

function drawRadialLight(targetCtx, x, y, r, colorInner, colorOuter) {
  const grad = targetCtx.createRadialGradient(x, y, 2, x, y, r);
  grad.addColorStop(0, colorInner);
  grad.addColorStop(1, colorOuter);
  targetCtx.fillStyle = grad;
  targetCtx.beginPath();
  targetCtx.arc(x, y, r, 0, Math.PI * 2);
  targetCtx.fill();
}

function drawLightingAndAtmosphere(time) {
  // 1. Offscreen additive lighting layer
  lightCtx.clearRect(0, 0, lightCanvas.width, lightCanvas.height);
  lightCtx.globalCompositeOperation = "lighter";

  // Hearth & wall torches: warm flickering amber/orange light pools
  for (const h of HEARTH_TILES) {
    const lx = h.tx * TILE_SIZE + 20;
    const ly = h.ty * TILE_SIZE + 20;
    const flicker =
      Math.sin(time * 0.011 + h.tx) * 7 +
      Math.cos(time * 0.023 + h.ty * 3) * 4;
    const intensity = 0.27 + Math.sin(time * 0.017 + h.tx) * 0.03;
    drawRadialLight(
      lightCtx,
      lx,
      ly,
      115 + flicker,
      `rgba(255, 140, 45, ${intensity.toFixed(3)})`,
      "rgba(255, 140, 45, 0)"
    );
  }

  // Ancient Obelisk: pulsing cool cyan/indigo arcane glow
  const obelisk = ENTITIES.find((e) => e.id === "ancient-obelisk");
  if (obelisk) {
    const ox = obelisk.tx * TILE_SIZE + 20;
    const oy = obelisk.ty * TILE_SIZE + 20;
    const pulse = 0.2 + Math.sin(time * 0.004) * 0.04;
    drawRadialLight(
      lightCtx,
      ox,
      oy,
      95 + Math.sin(time * 0.004) * 8,
      `rgba(80, 180, 255, ${pulse.toFixed(3)})`,
      "rgba(80, 180, 255, 0)"
    );
  }

  // Cursed Loot Chest: faint crimson/violet aura
  const chest = ENTITIES.find((e) => e.id === "loot-chest");
  if (chest) {
    const cx = chest.tx * TILE_SIZE + 20;
    const cy = chest.ty * TILE_SIZE + 20;
    drawRadialLight(
      lightCtx,
      cx,
      cy,
      68,
      "rgba(210, 50, 90, 0.18)",
      "rgba(210, 50, 90, 0)"
    );
  }

  // Player tiny lantern warmth
  drawRadialLight(
    lightCtx,
    game.player.x * TILE_SIZE,
    game.player.y * TILE_SIZE,
    58,
    "rgba(255, 195, 110, 0.12)",
    "rgba(255, 195, 110, 0)"
  );

  // Composite additive lights onto main canvas
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.drawImage(lightCanvas, 0, 0);
  ctx.restore();

  // 2. Warm evening sunset wash (golden amber sunbeams -> soft twilight rose edges)
  const sunset = ctx.createRadialGradient(
    canvas.width * 0.42,
    canvas.height * 0.35,
    80,
    canvas.width * 0.5,
    canvas.height * 0.5,
    430
  );
  sunset.addColorStop(0, "rgba(255, 195, 120, 0.16)");
  sunset.addColorStop(0.58, "rgba(245, 145, 95, 0.08)");
  sunset.addColorStop(1, "rgba(115, 65, 95, 0.24)");
  ctx.fillStyle = sunset;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function drawParticles() {
  // Warm golden dust motes
  ctx.fillStyle = "rgba(255, 232, 185, 0.32)";
  for (const dm of dustMotes) {
    ctx.fillRect(Math.round(dm.x), Math.round(dm.y), 2, 2);
  }

  // Floating embers
  for (const em of embers) {
    const alpha = Math.max(0, 1 - em.life);
    ctx.fillStyle = em.life < 0.45 ? `rgba(255, 210, 90, ${alpha})` : `rgba(240, 110, 35, ${alpha})`;
    ctx.fillRect(Math.round(em.x), Math.round(em.y), em.size, em.size);
  }

  // Obelisk rising cyan motes
  for (const om of obeliskMotes) {
    const alpha = (1 - om.life) * 0.75;
    ctx.fillStyle = `rgba(110, 205, 255, ${alpha})`;
    ctx.fillRect(Math.round(om.x), Math.round(om.y), 2, 2);
  }

  // Chest burst particles
  for (const p of burstParticles) {
    ctx.globalAlpha = Math.max(0, p.life);
    ctx.fillStyle = p.color;
    ctx.fillRect(Math.round(p.x), Math.round(p.y), 3, 3);
  }
  ctx.globalAlpha = 1;
}

function render(time) {
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (let ty = 0; ty < GRID_H; ty++) {
    for (let tx = 0; tx < GRID_W; tx++) {
      drawTile(tx, ty, MAP_ROWS[ty][tx], time);
    }
  }

  drawWallAmbientOcclusion();

  // Expanding/fading click-to-walk target rings
  for (const ring of game.walkRings) {
    const radius = 5 + (1 - ring.life) * 14;
    ctx.strokeStyle = `rgba(106, 169, 255, ${ring.life.toFixed(2)})`;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(ring.x, ring.y, radius, 0, Math.PI * 2);
    ctx.stroke();
  }

  for (const e of ENTITIES) {
    drawEntity(e, time);
  }

  drawPlayer(time);
  drawParticles();
  drawLightingAndAtmosphere(time);
}

let lastTime = performance.now();
function loop(now) {
  const dt = Math.min(0.05, (now - lastTime) / 1000);
  lastTime = now;
  updatePlayer(dt);
  updateParticles(dt);
  render(now);
  requestAnimationFrame(loop);
}

// ---------------------------------------------------------------------------
// 7. Input & Boot
// ---------------------------------------------------------------------------

function bindInputs() {
  window.addEventListener("keydown", (e) => {
    if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.code)) {
      e.preventDefault();
    }
    game.keys.add(e.code);

    if (e.code === "KeyE" && game.nearestEntity) {
      e.preventDefault();
      interactWithEntity(game.nearestEntity);
    } else if (e.code === "Escape") {
      closeInteraction();
    }
  });

  window.addEventListener("keyup", (e) => {
    game.keys.delete(e.code);
  });

  canvas.addEventListener("click", (e) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const tx = Math.floor(((e.clientX - rect.left) * scaleX) / TILE_SIZE);
    const ty = Math.floor(((e.clientY - rect.top) * scaleY) / TILE_SIZE);

    const clickedEntity = ENTITIES.find((ent) => ent.tx === tx && ent.ty === ty);
    if (clickedEntity) {
      interactWithEntity(clickedEntity);
      return;
    }

    const startTx = Math.floor(game.player.x);
    const startTy = Math.floor(game.player.y);
    const path = findPath(startTx, startTy, tx, ty);
    if (path.length > 0) {
      game.path = path;
      game.walkRings.push({
        x: tx * TILE_SIZE + 20,
        y: ty * TILE_SIZE + 20,
        life: 1.0,
      });
    }
  });

  dom.moodGrid.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-mood]");
    if (!btn) return;
    engine.moodOverride = btn.dataset.mood;
    dom.moodGrid.querySelectorAll(".mood-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
  });

  dom.tempSlider.addEventListener("input", (e) => {
    engine.temp = parseFloat(e.target.value);
    dom.tempVal.textContent = engine.temp.toFixed(2);
  });

  dom.topkSlider.addEventListener("input", (e) => {
    engine.topK = parseInt(e.target.value, 10);
    dom.topkVal.textContent = String(engine.topK);
  });

  dom.repSlider.addEventListener("input", (e) => {
    engine.repPenalty = parseFloat(e.target.value);
    dom.repVal.textContent = engine.repPenalty.toFixed(2);
  });

  dom.bestofSlider.addEventListener("input", (e) => {
    engine.bestOf = parseInt(e.target.value, 10);
    dom.bestofVal.textContent = String(engine.bestOf);
  });

  dom.seedInput.addEventListener("input", (e) => {
    engine.seed = e.target.value;
  });

  dom.prefixInput.addEventListener("input", (e) => {
    engine.prefix = e.target.value;
  });

  dom.boostInput.addEventListener("input", (e) => {
    engine.boostWords = e.target.value;
  });

  dom.banInput.addEventListener("input", (e) => {
    engine.banWords = e.target.value;
  });

  dom.dlgReroll.addEventListener("click", () => game.activeEntity && interactWithEntity(game.activeEntity));
  dom.tipReroll.addEventListener("click", () => game.activeEntity && interactWithEntity(game.activeEntity));
  dom.codexReroll.addEventListener("click", () => game.activeEntity && interactWithEntity(game.activeEntity));

  dom.dlgClose.addEventListener("click", closeInteraction);
  dom.tipClose.addEventListener("click", closeInteraction);
  dom.codexClose.addEventListener("click", closeInteraction);
}

async function boot() {
  bindInputs();
  requestAnimationFrame(loop);

  const t0 = performance.now();
  try {
    setEngineStatus("LOADING", "busy");
    engine.npc = await LocalNPC.load("./model_int8.onnx", "./tokenizer.json");
    engine.ready = true;

    dom.telLoad.textContent = `${(performance.now() - t0).toFixed(0)} ms`;
    setEngineStatus("READY", "ready");
  } catch (err) {
    console.error("Model load failed:", err);
    setEngineStatus("ERROR", "error");
  }
}

boot();
