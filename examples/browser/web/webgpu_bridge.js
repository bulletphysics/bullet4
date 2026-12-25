// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// WebGPU bridge for Bullet 4 Example Browser (WebAssembly):
//   1. window.B4PT      — WebGPU TinyPathTracer (rendering backend, independent of physics, all examples)
//   2. window.B4WujiGPU — WebGPU Wuji Hand 2 parallel compute engine (physics backend, 1..64 hands)

const params = new URLSearchParams(window.location.search);
const allowCpuWebGpu = params.get('cpu') === '1';
const isMobileViewport = window.matchMedia('(max-width: 900px), (pointer: coarse) and (max-width: 1024px)').matches;

function setToast(msg) {
  const el = document.getElementById('gpu-toast');
  if (!el) return;
  if (msg) {
    el.textContent = msg;
    el.classList.add('show');
  } else {
    el.classList.remove('show');
  }
}

function isSoftwareAdapter(adapter) {
  const info = adapter.info || {};
  return Boolean(
    info.isFallbackAdapter ||
    adapter.isFallbackAdapter ||
    /swiftshader|llvmpipe|software/i.test(`${info.vendor || ''} ${info.architecture || ''} ${info.description || ''}`)
  );
}

// ---------------------------------------------------------------------------
// 1. WebGPU Path Tracer (TinyPathTracer WGSL)
// ---------------------------------------------------------------------------
const ptState = {
  probed: false,
  supported: false,
  reason: 'Checking WebGPU...',
  enabled: false,
  compiling: false,
  ready: false,
  status: '',
  pt: null,
  initPromise: null,
  pending: null,
  sceneLoaded: false,
  userExposure: false,
  lastW: 0,
  lastH: 0,
};

function updateToastFromStates() {
  if (ptState.compiling && ptState.status) {
    setToast(ptState.status);
  } else if (wujiState.compiling && wujiState.status) {
    setToast(wujiState.status);
  } else {
    setToast('');
  }
}

async function ensurePtInit() {
  if (ptState.ready) return true;
  if (ptState.initPromise) return ptState.initPromise;
  const ptCanvas = document.getElementById('pt-canvas');
  if (!ptCanvas) return false;
  ptState.compiling = true;
  ptState.status = 'Compiling WebGPU path tracer...';
  updateToastFromStates();
  ptState.initPromise = (async () => {
    try {
      const ver = document.documentElement.getAttribute('data-ver') || '';
      const q = ver ? `?v=${ver}` : '';
      const { WebGPUPathTracer } = await import(`./pathtracer/pathtracer.js${q}`);
      const pt = await WebGPUPathTracer.create(ptCanvas, './pathtracer/shaders', (title, detail, frac) => {
        const pct = Math.round((frac || 0) * 100);
        ptState.status = `WebGPU Path Tracer (${pct}%): ${detail || title || 'compiling...'}`;
        updateToastFromStates();
      });
      if (isMobileViewport) {
        pt.settings.renderScale = 0.65;
        pt.settings.atrousPasses = 3;
        pt.settings.specAtrousPasses = 2;
      } else {
        pt.settings.renderScale = 0.75;
      }
      ptState.pt = pt;
      ptState.ready = true;
      ptState.compiling = false;
      ptState.status = '';
      ptState.sceneLoaded = false;
      ptCanvas.style.display = ptState.enabled ? 'block' : 'none';
      updateToastFromStates();
      return true;
    } catch (e) {
      console.warn('[B4PT] WebGPU path tracer unavailable:', e);
      ptState.supported = false;
      ptState.enabled = false;
      ptState.compiling = false;
      ptState.ready = false;
      ptState.reason = e?.message || 'WebGPU path tracer failed to initialize';
      ptState.status = '';
      ptCanvas.style.display = 'none';
      updateToastFromStates();
      return false;
    } finally {
      ptState.initPromise = null;
    }
  })();
  return ptState.initPromise;
}

window.B4PT = {
  isSupported: () => (ptState.supported ? 1 : 0),
  isEnabled: () => (ptState.enabled ? 1 : 0),
  isReady: () => (ptState.ready ? 1 : 0),
  isCompiling: () => (ptState.compiling ? 1 : 0),
  statusText: () => ptState.status || (ptState.supported ? '' : ptState.reason),
  setCanvasVisible: (vis) => {
    const ptCanvas = document.getElementById('pt-canvas');
    if (ptCanvas) ptCanvas.style.display = vis ? 'block' : 'none';
  },
  setEnabled: (flag) => {
    const want = Boolean(flag);
    if (want && !ptState.supported) return;
    ptState.enabled = want;
    const ptCanvas = document.getElementById('pt-canvas');
    if (want) {
      if (ptState.ready && ptCanvas) {
        ptCanvas.style.display = 'block';
        ptState.pt?.resetHistory(false);
      } else {
        ensurePtInit();
      }
    } else if (ptCanvas) {
      ptCanvas.style.display = 'none';
    }
    updateToastFromStates();
  },
  beginScene: (upAxis, bgR, bgG, bgB, lx, ly, lz) => {
    ptState.pending = {
      upAxis,
      bg: [bgR, bgG, bgB],
      light: [lx, ly, lz],
      textures: [],
      shapes: [],
    };
  },
  addTexture: (rgbaPtr, w, h) => {
    if (!ptState.pending || !window.Module?.HEAPU8) return;
    const len = w * h * 4;
    const rgba = new Uint8Array(Module.HEAPU8.buffer, rgbaPtr, len).slice();
    ptState.pending.textures.push({ width: w, height: h, rgba, filter: 1 });
  },
  addShape: (vertsPtr, numVerts, idxPtr, numIndices, texIdx, matKind, param, coat, coatFuzz, coatGrazing) => {
    if (!ptState.pending || !window.Module?.HEAPF32 || !window.Module?.HEAP32) return;
    const vertices = (vertsPtr && numVerts > 0)
      ? new Float32Array(Module.HEAPF32.buffer, vertsPtr, numVerts * 9).slice()
      : new Float32Array(0);
    const indices = (idxPtr && numIndices > 0)
      ? new Int32Array(Module.HEAP32.buffer, idxPtr, numIndices).slice()
      : new Int32Array(0);
    ptState.pending.shapes.push({
      kind: 'mesh',
      vertices,
      indices,
      texture: texIdx,
      material: matKind,
      param,
      coat,
      coatFuzz,
      coatGrazing,
    });
  },
  finishScene: (instPtr, numInstances) => {
    if (!ptState.ready || !ptState.pt || !ptState.pending || !window.Module?.HEAPF32) return;
    const f = Module.HEAPF32;
    const base = instPtr >> 2;
    const instances = new Array(numInstances);
    for (let i = 0; i < numInstances; i++) {
      const o = base + i * 16;
      instances[i] = {
        shape: Math.round(f[o + 0]),
        pos: [f[o + 1], f[o + 2], f[o + 3]],
        orn: [f[o + 4], f[o + 5], f[o + 6], f[o + 7]],
        scale: [f[o + 8], f[o + 9], f[o + 10]],
        color: [f[o + 11], f[o + 12], f[o + 13], f[o + 14]],
      };
    }
    const p = ptState.pending;
    const up = p.upAxis === 2 ? [0, 0, 1] : [0, 1, 0];
    const isWhiteStudio = p.bg[0] > 0.88 && p.bg[1] > 0.88 && p.bg[2] > 0.88;
    let lights;
    if (isWhiteStudio) {
      // Seamless white studio + softbox (matching pybullet.org/metamorphysics Wuji look)
      const size = 0.8;
      const rad = 12.0;
      lights = {
        up,
        skyZenith: [0.80, 0.80, 0.81],
        skyHorizon: [0.90, 0.90, 0.905],
        skyGround: [0.55, 0.55, 0.55],
        bgOn: true,
        bg: [
          [0.96, 0.96, 0.965],
          [0.96, 0.96, 0.965],
          [0.90, 0.90, 0.905],
          [0.90, 0.90, 0.905],
        ],
        lampOn: true,
        lampSeen: false,
        lampQ: p.upAxis === 2 ? [0.10 - 0.5 * size, -0.25 - 0.5 * size, 1.30] : [-0.4, 2.2, -0.4],
        lampU: p.upAxis === 2 ? [0, size, 0] : [size, 0, 0],
        lampV: p.upAxis === 2 ? [size, 0, 0] : [0, 0, size],
        lampEmit: [rad, rad, 0.98 * rad],
      };
      if (!ptState.userExposure) ptState.pt.settings.exposure = 0.72;
    } else {
      const lLen = Math.hypot(p.light[0], p.light[1], p.light[2]) || 1;
      lights = {
        up,
        skyZenith: [0.24, 0.42, 0.74],
        skyHorizon: [0.72, 0.82, 0.94],
        skyGround: [0.22, 0.24, 0.28],
        sunOn: true,
        sunDir: [p.light[0] / lLen, p.light[1] / lLen, p.light[2] / lLen],
        sunRadiance: [3.2, 3.0, 2.7],
        sunDisk: [20.0, 18.0, 15.0],
        bgOn: false,
        lampOn: false,
      };
      if (!ptState.userExposure) ptState.pt.settings.exposure = 0.95;
    }
    ptState.pt.loadScene({
      textures: p.textures,
      shapes: p.shapes,
      instances,
      lights,
    });
    ptState.pending = null;
    ptState.sceneLoaded = true;
  },
  updateInstances: (instPtr, numInstances) => {
    if (!ptState.ready || !ptState.pt || !ptState.sceneLoaded || !window.Module?.HEAPF32) return;
    const f = Module.HEAPF32;
    const base = instPtr >> 2;
    ptState.pt.updateInstances((insts) => {
      const n = Math.min(numInstances, insts.length);
      for (let i = 0; i < n; i++) {
        const o = base + i * 16;
        const dst = insts[i];
        dst.pos[0] = f[o + 1]; dst.pos[1] = f[o + 2]; dst.pos[2] = f[o + 3];
        dst.orn[0] = f[o + 4]; dst.orn[1] = f[o + 5]; dst.orn[2] = f[o + 6]; dst.orn[3] = f[o + 7];
        dst.scale[0] = f[o + 8]; dst.scale[1] = f[o + 9]; dst.scale[2] = f[o + 10];
      }
    });
  },
  render: (ex, ey, ez, tx, ty, tz, ux, uy, uz, fovYDeg, cssW, cssH, moved) => {
    if (!ptState.ready || !ptState.pt || !ptState.sceneLoaded) return;
    const ptCanvas = document.getElementById('pt-canvas');
    if (ptCanvas && ptCanvas.style.display !== 'block') ptCanvas.style.display = 'block';
    const dpr = Math.min(window.devicePixelRatio || 1, isMobileViewport ? 1.25 : 1.5);
    const w = Math.max(64, Math.round(cssW * dpr));
    const h = Math.max(64, Math.round(cssH * dpr));
    if (w !== ptState.lastW || h !== ptState.lastH) {
      ptState.pt.resize(w, h);
      ptState.lastW = w;
      ptState.lastH = h;
    }
    ptState.pt.render({ eye: [ex, ey, ez], target: [tx, ty, tz], up: [ux, uy, uz], fovY: fovYDeg }, Boolean(moved));
  },
  getScale: () => ptState.pt?.settings.renderScale ?? 0.75,
  setScale: (v) => {
    if (!ptState.pt) return;
    ptState.pt.settings.renderScale = Math.max(0.25, Math.min(1.0, v));
    if (ptState.lastW > 0 && ptState.lastH > 0) ptState.pt.resize(ptState.lastW, ptState.lastH);
  },
  getExposure: () => ptState.pt?.settings.exposure ?? 0.9,
  setExposure: (v) => {
    if (!ptState.pt) return;
    ptState.userExposure = true;
    ptState.pt.settings.exposure = Math.max(0.1, Math.min(4.0, v));
  },
  getTonemap: () => ptState.pt?.settings.tonemap ?? 1,
  setTonemap: (v) => { if (ptState.pt) ptState.pt.settings.tonemap = v | 0; },
  getDenoise: () => (ptState.pt?.settings.denoise ? 1 : 0),
  setDenoise: (v) => { if (ptState.pt) ptState.pt.settings.denoise = Boolean(v); },
  getTaa: () => (ptState.pt?.settings.taa ? 1 : 0),
  setTaa: (v) => { if (ptState.pt) ptState.pt.settings.taa = Boolean(v); },
  getSharc: () => (ptState.pt?.settings.sharcEnabled ? 1 : 0),
  setSharc: (v) => { if (ptState.pt) ptState.pt.settings.sharcEnabled = Boolean(v); },
};

// ---------------------------------------------------------------------------
// 2. WebGPU Physics Engine for Wuji Hand 2 (1 / 4 / 16 / 64 parallel hands)
// ---------------------------------------------------------------------------
const handsQuery = parseInt(params.get('hands') || '16', 10);
const wujiState = {
  supported: false,
  reason: 'Checking WebGPU...',
  enabled: false,
  compiling: false,
  ready: false,
  status: '',
  hands: [1, 4, 16, 64].includes(handsQuery) ? handsQuery : 16,
  seed: 2027,
  trainCfg: false,
  kernels: null,
  sim: null,
  simHands: 0,
  poses: null,
  posesPending: false,
  countersPending: false,
  stats: new Float64Array(6), // goalsTotal, goalsPerMin, drops, episodes, oriErr, steps
  stepCounter: 0,
  initPromise: null,
};

function requestWujiPoses() {
  if (wujiState.posesPending || !wujiState.sim) return;
  wujiState.posesPending = true;
  const s = wujiState.sim;
  s.poses()
    .then((p) => { if (s === wujiState.sim) wujiState.poses = p; })
    .catch(() => {})
    .finally(() => { wujiState.posesPending = false; });
}

function requestWujiCounters() {
  if (wujiState.countersPending || !wujiState.sim) return;
  wujiState.countersPending = true;
  const s = wujiState.sim;
  s.counters()
    .then((c) => {
      if (s !== wujiState.sim) return;
      const mins = Math.max(1e-6, c.steps * s.k.stepDt / 60.0);
      const gpm = c.total.goalsTotal / (mins * Math.max(1, c.numWorlds));
      let oriSum = 0;
      for (let i = 0; i < c.numWorlds; i++) oriSum += c.arrays.oriError[i];
      wujiState.stats[0] = c.total.goalsTotal;
      wujiState.stats[1] = gpm;
      wujiState.stats[2] = c.total.drops;
      wujiState.stats[3] = c.total.episodes;
      wujiState.stats[4] = oriSum / Math.max(1, c.numWorlds);
      wujiState.stats[5] = c.steps;
    })
    .catch(() => {})
    .finally(() => { wujiState.countersPending = false; });
}

async function ensureWujiSim() {
  if (wujiState.ready && wujiState.sim && wujiState.simHands === wujiState.hands) return true;
  if (wujiState.initPromise) return wujiState.initPromise;
  wujiState.compiling = true;
  wujiState.ready = false;
  wujiState.status = wujiState.kernels
    ? `Starting ${wujiState.hands} Wuji hands on WebGPU...`
    : 'Compiling WebGPU Wuji Hand kernels (cached after first visit)...';
  updateToastFromStates();
  wujiState.initPromise = (async () => {
    try {
      const ver = document.documentElement.getAttribute('data-ver') || '';
      const q = ver ? `?v=${ver}` : '';
      const { WujiGpuKernels, WujiGpuSim } = await import(`./wuji_gpu/wuji_gpu.js${q}`);
      if (!wujiState.kernels) {
        wujiState.kernels = await WujiGpuKernels.create({
          onProgress: (text, frac) => {
            const pct = Math.round((frac || 0) * 100);
            wujiState.status = `WebGPU Physics (${pct}%): ${text}`;
            updateToastFromStates();
          },
        });
        wujiState.kernels.device.lost.then((info) => {
          wujiState.supported = false;
          wujiState.enabled = false;
          wujiState.ready = false;
          wujiState.reason = `WebGPU device lost: ${info.message}`;
        });
      }
      const targetHands = wujiState.hands;
      const old = wujiState.sim;
      const sim = await WujiGpuSim.create({ numWorlds: targetHands, kernels: wujiState.kernels });
      sim.useTrainParams(wujiState.trainCfg);
      sim.reset(wujiState.seed);
      wujiState.sim = sim;
      wujiState.simHands = targetHands;
      wujiState.poses = null;
      wujiState.stats.fill(0);
      wujiState.ready = true;
      wujiState.compiling = false;
      wujiState.status = '';
      if (old) setTimeout(() => old.destroy(), 1500);
      requestWujiPoses();
      updateToastFromStates();
      return true;
    } catch (e) {
      console.warn('[B4WujiGPU] WebGPU physics failed:', e);
      wujiState.supported = false;
      wujiState.enabled = false;
      wujiState.ready = false;
      wujiState.compiling = false;
      wujiState.reason = e?.message || 'WebGPU physics unavailable';
      wujiState.status = '';
      updateToastFromStates();
      return false;
    } finally {
      wujiState.initPromise = null;
      if (!wujiState.compiling) {
        wujiState.status = '';
        updateToastFromStates();
      }
      if (wujiState.enabled && wujiState.ready && wujiState.simHands !== wujiState.hands) {
        ensureWujiSim();
      }
    }
  })();
  return wujiState.initPromise;
}

window.B4WujiGPU = {
  isSupported: () => (wujiState.supported ? 1 : 0),
  isEnabled: () => (wujiState.enabled ? 1 : 0),
  isReady: () => (wujiState.ready && wujiState.sim && wujiState.simHands === wujiState.hands ? 1 : 0),
  isCompiling: () => (wujiState.compiling ? 1 : 0),
  numHands: () => wujiState.hands,
  statusText: () => wujiState.status || (wujiState.supported ? '' : wujiState.reason),
  setEnabled: (flag) => {
    const want = Boolean(flag);
    if (want && !wujiState.supported) return;
    wujiState.enabled = want;
    if (want) ensureWujiSim();
    updateToastFromStates();
  },
  setHands: (n) => {
    const clamped = Math.max(1, Math.min(64, n | 0));
    if (wujiState.hands === clamped) return;
    wujiState.hands = clamped;
    if (wujiState.enabled) ensureWujiSim();
  },
  reset: (seed, trainCfg) => {
    wujiState.seed = seed >>> 0;
    wujiState.trainCfg = Boolean(trainCfg);
    if (wujiState.sim && wujiState.simHands === wujiState.hands) {
      wujiState.sim.useTrainParams(wujiState.trainCfg);
      wujiState.sim.reset(wujiState.seed);
      wujiState.stats.fill(0);
      requestWujiPoses();
    } else if (wujiState.enabled) {
      ensureWujiSim();
    }
  },
  step: (n) => {
    if (!wujiState.ready || !wujiState.sim || wujiState.simHands !== wujiState.hands) return;
    if (n > 0) {
      wujiState.sim.step(n);
      wujiState.stepCounter += n;
    }
    requestWujiPoses();
    if (wujiState.stepCounter % 15 === 0 || wujiState.stepCounter <= 2) requestWujiCounters();
  },
  copyPoses: (dstPtr, maxFloats) => {
    if (!wujiState.poses || !window.Module?.HEAPF32) return 0;
    const n = Math.min(wujiState.poses.length, maxFloats);
    Module.HEAPF32.set(wujiState.poses.subarray(0, n), dstPtr >> 2);
    return n;
  },
  copyStats: (dstPtr) => {
    if (!window.Module?.HEAPF64) return;
    Module.HEAPF64.set(wujiState.stats, dstPtr >> 3);
  },
  setPull: (world, lx, ly, lz, tx, ty, tz) => {
    if (wujiState.sim) wujiState.sim.setPull({ world: world | 0, local: [lx, ly, lz], target: [tx, ty, tz] });
  },
  clearPull: () => {
    if (wujiState.sim) wujiState.sim.setPull(null);
  },
};

// ---------------------------------------------------------------------------
// 3. Probe WebGPU once at startup & honor URL defaults (?render=, ?physics=)
// ---------------------------------------------------------------------------
(async function probeWebGpu() {
  if (!navigator.gpu) {
    ptState.reason = 'No WebGPU in this browser (using WebGL2)';
    wujiState.reason = 'No WebGPU in this browser (using CPU Wasm)';
    ptState.probed = true;
    return;
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      ptState.reason = 'No WebGPU GPU adapter found';
      wujiState.reason = 'No WebGPU GPU adapter found';
      ptState.probed = true;
      return;
    }
    const sw = isSoftwareAdapter(adapter);
    if (sw && !allowCpuWebGpu) {
      ptState.reason = 'Software WebGPU detected (add ?cpu=1 to force)';
      wujiState.reason = 'Software WebGPU detected (add ?cpu=1 to force)';
      ptState.probed = true;
      return;
    }
    ptState.supported = true;
    ptState.reason = '';

    const maxSB = adapter.limits?.maxStorageBuffersPerShaderStage || 0;
    if (maxSB >= 9) {
      wujiState.supported = true;
      wujiState.reason = '';
    } else {
      wujiState.reason = `GPU binds ${maxSB} storage buffers (Wuji WebGPU needs 9)`;
    }
    ptState.probed = true;

    // Default rendering: WebGPU path tracer when hardware WebGPU is available (matching pybullet.org/metamorphysics),
    // unless ?render=webgl2 is specified.
    const renderParam = params.get('render') || params.get('backend');
    const wantPt = renderParam ? (renderParam === 'pathtracer' || renderParam === 'webgpu') : true;
    if (wantPt && ptState.supported) {
      ptState.enabled = true;
      ensurePtInit();
    }

    // Default physics: CPU (instant frame 0), or WebGPU if ?physics=webgpu / ?physics=gpu
    const physParam = params.get('physics');
    if ((physParam === 'webgpu' || physParam === 'gpu') && wujiState.supported) {
      wujiState.enabled = true;
      ensureWujiSim();
    }
  } catch (e) {
    ptState.reason = e?.message || 'WebGPU probe failed';
    wujiState.reason = ptState.reason;
    ptState.probed = true;
  }
})();
