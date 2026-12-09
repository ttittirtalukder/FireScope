(() => {
  const SESSION_ID = "web-" + Math.random().toString(36).slice(2, 10);
  const LEVEL_COLORS = {
    0: "#22c55e",
    1: "#eab308",
    2: "#f97316",
    3: "#ef4444",
    4: "#dc2626",
  };

  const canvas = document.getElementById("demo-canvas");
  const ctx = canvas.getContext("2d");
  const riskCanvas = document.getElementById("risk-chart");
  const riskCtx = riskCanvas.getContext("2d");
  const hiddenVideo = document.getElementById("hidden-video");
  const emptyOverlay = document.getElementById("canvas-empty-overlay");

  let activeTab = "simulator";
  let engineStatus = null;
  let simStartMs = performance.now();
  let lastSimPostMs = 0;
  let simScenario = "l0";
  let simAnimId = null;
  let uploadAnimId = null;
  let webcamAnimId = null;
  let webcamStream = null;
  let uploadedImage = null;
  let uploadedIsVideo = false;
  let customStoveRoi = null;
  let draggingRoi = null;
  let lastAnalysis = null;
  let lastAnalyzeMs = 0;
  let inFlight = false;
  let riskHistory = [];
  let lastFrameTime = performance.now();
  let smoothedFps = 0;

  // Smoke particles for simulator visual polish
  const particles = Array.from({ length: 28 }, () => ({
    x: 0.5,
    y: 0.5,
    vx: (Math.random() - 0.5) * 0.4,
    vy: -0.6 - Math.random() * 0.9,
    r: 8 + Math.random() * 14,
    alpha: Math.random(),
  }));

  async function fetchStatus() {
    try {
      const res = await fetch("/api/status");
      engineStatus = await res.json();
      const pill = document.getElementById("engine-status-pill");
      const text = document.getElementById("engine-status-text");
      const banner = document.getElementById("demo-mode-banner");

      if (engineStatus.yolo_ready) {
        pill.classList.remove("status-demo");
        pill.classList.add("status-yolo");
        text.textContent = engineStatus.classifier_ready ? "YOLO + GBM Ready" : "YOLO + Rule Engine";
        banner.innerHTML = `<strong>Full Vision Mode:</strong> <code>best.pt</code> + COCO detector active${engineStatus.classifier_ready ? " with <code>severity_gbm.joblib</code>" : " (rule-based severity)"}.`;
      } else {
        pill.classList.add("status-demo");
        text.textContent = "Demo / Rule-Based Mode";
        banner.innerHTML = `<strong>Demo Mode:</strong> Using <code>firescope_core.py</code> rule engine + heuristic color/smoke detection. Drop <code>best.pt</code> in <code>models/</code> for full YOLO.`;
      }
    } catch (err) {
      document.getElementById("engine-status-text").textContent = "Server offline";
    }
  }

  async function resetBackendSession() {
    riskHistory = [];
    lastAnalysis = null;
    simStartMs = performance.now();
    drawRiskChart();
    try {
      await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: SESSION_ID }),
      });
    } catch (_) {}
  }

  function updateTelemetryUI(data) {
    if (!data || !data.features) return;
    lastAnalysis = data;
    const lvl = data.level ?? 0;

    const banner = document.getElementById("live-severity-banner");
    banner.className = `severity-banner level-${lvl}`;
    document.getElementById("live-level-tag").textContent = `L${lvl}`;
    document.getElementById("live-score").textContent = Number(data.score).toFixed(1);
    document.getElementById("live-level-name").textContent = data.level_name || `Level ${lvl}`;
    document.getElementById("live-action").textContent = data.action || "";
    document.getElementById("live-raw-level").textContent = `L${data.raw_level ?? lvl}`;
    document.getElementById("live-infer-mode").textContent = data.mode || "demo";

    const f = data.features;
    setFeatBar("flame_area", f.flame_area, f.flame_area / 0.25, 3);
    setFeatBar("smoke_area", f.smoke_area, f.smoke_area / 0.30, 3);
    setFeatBar("stove_overlap", f.stove_overlap, f.stove_overlap, 2);
    setFeatBar("person", f.person, f.person, 0);
    setFeatBar("fire_conf", f.fire_conf, f.fire_conf, 2);
    setFeatBar("growth", f.growth, Math.abs(f.growth) / 0.03, 4);
    setFeatBar("flicker", f.flicker, f.flicker / 0.6, 3);
    setFeatBar("smoke_trend", f.smoke_trend, Math.abs(f.smoke_trend) / 0.03, 4);
    setFeatBar("unattended_sec", f.unattended_sec, f.unattended_sec / 65.0, 1, "s");
    setFeatBar("fire_persist", f.fire_persist, f.fire_persist, 2);

    riskHistory.push({ score: Number(data.score) || 0, level: lvl });
    if (riskHistory.length > 70) riskHistory.shift();
    drawRiskChart();
  }

  function setFeatBar(name, val, ratio, decimals, suffix = "") {
    const row = document.querySelector(`.feat-row[data-feat="${name}"]`);
    if (!row) return;
    const clamped = Math.max(0, Math.min(1, Number(ratio) || 0));
    row.querySelector(".feat-val").textContent = `${Number(val).toFixed(decimals)}${suffix}`;
    row.querySelector(".feat-fill").style.width = `${(clamped * 100).toFixed(1)}%`;
  }

  function drawRiskChart() {
    const w = riskCanvas.width;
    const h = riskCanvas.height;
    riskCtx.clearRect(0, 0, w, h);

    // Grid lines
    riskCtx.strokeStyle = "rgba(255,255,255,0.08)";
    riskCtx.lineWidth = 1;
    [0.25, 0.5, 0.75].forEach((p) => {
      const y = h * p;
      riskCtx.beginPath();
      riskCtx.moveTo(0, y);
      riskCtx.lineTo(w, y);
      riskCtx.stroke();
    });

    if (riskHistory.length < 2) return;
    const step = w / Math.max(1, riskHistory.length - 1);
    riskCtx.beginPath();
    riskHistory.forEach((pt, idx) => {
      const x = idx * step;
      const y = h - (Math.max(0, Math.min(10, pt.score)) / 10) * (h - 10) - 5;
      if (idx === 0) riskCtx.moveTo(x, y);
      else riskCtx.lineTo(x, y);
    });
    const last = riskHistory[riskHistory.length - 1];
    riskCtx.strokeStyle = LEVEL_COLORS[last.level] || "#ff6b35";
    riskCtx.lineWidth = 2.2;
    riskCtx.stroke();
  }

  function drawDetectionsAndHud(analysis, frameW, frameH) {
    if (!analysis) return;
    const sx = canvas.width / frameW;
    const sy = canvas.height / frameH;
    const boxes = analysis.boxes || {};

    if (boxes.stove) {
      const [x1, y1, x2, y2] = boxes.stove;
      ctx.save();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      ctx.fillStyle = "#7dd3fc";
      ctx.font = "12px JetBrains Mono, monospace";
      ctx.fillText("stove ROI", x1 * sx + 4, Math.min(canvas.height - 6, y2 * sy + 14));
      ctx.restore();
    }

    const boxSpecs = [
      ["fire", "#ef4444"],
      ["smoke", "#94a3b8"],
      ["person", "#f59e0b"],
    ];
    boxSpecs.forEach(([key, color]) => {
      (boxes[key] || []).forEach((b) => {
        const [x1, y1, x2, y2, conf] = b;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
        ctx.fillStyle = color;
        ctx.font = "bold 12px JetBrains Mono, monospace";
        ctx.fillText(`${key} ${Number(conf).toFixed(2)}`, x1 * sx + 3, Math.max(14, y1 * sy - 5));
      });
    });

    // Top HUD matching demo_live.py
    const lvl = analysis.level ?? 0;
    const color = LEVEL_COLORS[lvl] || "#22c55e";
    ctx.fillStyle = "rgba(15, 20, 28, 0.84)";
    ctx.fillRect(0, 0, canvas.width, 54);
    ctx.fillStyle = color;
    ctx.font = "bold 16px Space Grotesk, sans-serif";
    ctx.fillText(`${analysis.level_name}   score ${Number(analysis.score).toFixed(1)}/10`, 12, 22);
    ctx.font = "600 13px Inter, sans-serif";
    ctx.fillText(analysis.action || "", 12, 43);
  }

  // =========================================================================
  // TAB 1: Kitchen Scenario Simulator
  // =========================================================================
  const SCENARIO_PRESETS = {
    l0: { person: true, baseArea: 0.011, growth: 0.0, smoke: 0.0, outsideStove: false },
    l1: { person: true, baseArea: 0.042, growth: 0.001, smoke: 0.03, outsideStove: false },
    l2: { person: false, baseArea: 0.036, growth: 0.0045, smoke: 0.08, outsideStove: false },
    l3: { person: false, baseArea: 0.115, growth: 0.009, smoke: 0.19, outsideStove: true },
    l4: { person: false, baseArea: 0.245, growth: 0.014, smoke: 0.30, outsideStove: true },
  };

  function getSimSceneBoxes(elapsedSec) {
    const W = 640, H = 360;
    const preset = SCENARIO_PRESETS[simScenario];
    const intensity = parseFloat(document.getElementById("sim-intensity").value) || 1.0;
    const personOn = document.getElementById("sim-person-toggle").checked;

    const stove = [170, 175, 450, 338];
    const flickerWave = 1 + 0.08 * Math.sin(elapsedSec * 9.5) + 0.05 * Math.cos(elapsedSec * 14.3);
    const areaFrac = Math.min(
      0.42,
      (preset.baseArea + preset.growth * Math.min(elapsedSec, 10)) * intensity * flickerWave
    );
    const targetPx = areaFrac * W * H;
    const fw = Math.min(480, Math.max(26, Math.sqrt(targetPx * 1.25)));
    const fh = Math.min(260, Math.max(24, targetPx / fw));

    const fxCenter = preset.outsideStove ? 360 : 305;
    const fyBottom = preset.outsideStove ? 255 : 230;
    const fireBox = [
      Math.max(16, fxCenter - fw / 2),
      Math.max(58, fyBottom - fh),
      Math.min(W - 16, fxCenter + fw / 2),
      fyBottom,
      0.91,
    ];

    const smokeBoxes = [];
    const smokeFrac = Math.min(0.45, preset.smoke * intensity);
    if (smokeFrac > 0.005) {
      const sPx = smokeFrac * W * H;
      const sw = Math.min(540, Math.sqrt(sPx * 1.7));
      const sh = Math.min(180, sPx / sw);
      smokeBoxes.push([
        Math.max(20, fxCenter - sw / 2),
        Math.max(56, fireBox[1] - sh * 0.72),
        Math.min(W - 20, fxCenter + sw / 2),
        Math.max(88, fireBox[1] + 15),
        0.82,
      ]);
    }

    const personBoxes = personOn ? [[38, 92, 160, 345, 0.94]] : [];
    return { W, H, stove, fire: [fireBox], smoke: smokeBoxes, person: personBoxes, elapsedSec };
  }

  function renderSimulatedKitchen(scene) {
    const { W, H, stove, fire, smoke, person } = scene;
    // Kitchen wall & tiles
    const bgGrad = ctx.createLinearGradient(0, 0, 0, H);
    bgGrad.addColorStop(0, "#121824");
    bgGrad.addColorStop(0.68, "#18202e");
    bgGrad.addColorStop(1, "#0d1118");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = "rgba(255,255,255,0.04)";
    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 40) {
      ctx.beginPath(); ctx.moveTo(x, 54); ctx.lineTo(x, 245); ctx.stroke();
    }
    for (let y = 70; y < 245; y += 35) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }

    // Range hood
    ctx.fillStyle = "#222b3a";
    ctx.fillRect(195, 54, 230, 34);
    ctx.fillStyle = "#2e394d";
    ctx.fillRect(175, 88, 270, 14);

    // Counter & stove body
    ctx.fillStyle = "#1b2230";
    ctx.fillRect(0, 245, W, H - 245);
    ctx.fillStyle = "#2b3547";
    ctx.fillRect(stove[0], stove[1] + 45, stove[2] - stove[0], stove[3] - stove[1] - 45);
    // Pan / burner
    ctx.fillStyle = "#11161f";
    ctx.fillRect(245, 218, 120, 14);
    ctx.fillRect(365, 222, 48, 5);

    // Person silhouette
    if (person.length) {
      const [px1, py1, px2, py2] = person[0];
      const cx = (px1 + px2) / 2;
      ctx.fillStyle = "rgba(245, 158, 11, 0.25)";
      ctx.beginPath();
      ctx.arc(cx, py1 + 32, 24, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.roundRect(px1 + 14, py1 + 62, px2 - px1 - 28, py2 - py1 - 66, 18);
      ctx.fill();
    }

    // Smoke particles
    if (smoke.length) {
      const [sx1, sy1, sx2, sy2] = smoke[0];
      particles.forEach((p) => {
        p.y += p.vy * 0.012;
        p.x += p.vx * 0.01;
        if (p.y < 0) { p.y = 1; p.x = Math.random(); }
        const px = sx1 + p.x * (sx2 - sx1);
        const py = sy1 + p.y * (sy2 - sy1);
        ctx.fillStyle = "rgba(180, 192, 210, 0.18)";
        ctx.beginPath();
        ctx.arc(px, py, p.r, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Flame glow & tongues
    const [fx1, fy1, fx2, fy2] = fire[0];
    const fcx = (fx1 + fx2) / 2;
    const rad = Math.max(fx2 - fx1, fy2 - fy1) * 0.75;
    const glow = ctx.createRadialGradient(fcx, (fy1 + fy2) / 2, 6, fcx, (fy1 + fy2) / 2, rad);
    glow.addColorStop(0, "rgba(255, 235, 130, 0.9)");
    glow.addColorStop(0.45, "rgba(255, 115, 25, 0.65)");
    glow.addColorStop(1, "rgba(239, 68, 68, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(fx1 - 25, fy1 - 25, fx2 - fx1 + 50, fy2 - fy1 + 50);

    // Stylized flame triangles
    for (let i = 0; i < 5; i++) {
      const offset = ((i - 2) / 4) * (fx2 - fx1) * 0.65;
      const sway = Math.sin(scene.elapsedSec * 12 + i) * 7;
      ctx.fillStyle = i % 2 === 0 ? "rgba(255, 145, 30, 0.82)" : "rgba(255, 220, 95, 0.85)";
      ctx.beginPath();
      ctx.moveTo(fcx + offset - 18, fy2);
      ctx.quadraticCurveTo(fcx + offset + sway, (fy1 + fy2) / 2, fcx + offset + sway * 0.7, fy1);
      ctx.quadraticCurveTo(fcx + offset + 18, (fy1 + fy2) / 2, fcx + offset + 18, fy2);
      ctx.closePath();
      ctx.fill();
    }
  }

  async function simTick(now) {
    if (activeTab !== "simulator") return;
    const dt = (now - lastFrameTime) / 1000;
    lastFrameTime = now;
    if (dt > 0) smoothedFps = 0.9 * smoothedFps + 0.1 * (1 / dt);
    document.getElementById("fps-readout").textContent = `${smoothedFps.toFixed(1)} FPS`;

    const elapsedSec = (now - simStartMs) / 1000;
    const scene = getSimSceneBoxes(elapsedSec);
    renderSimulatedKitchen(scene);
    drawDetectionsAndHud(lastAnalysis, scene.W, scene.H);

    if (now - lastSimPostMs > 200 && !inFlight) {
      lastSimPostMs = now;
      inFlight = true;
      fetch("/api/simulate_step", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: SESSION_ID,
          t: elapsedSec,
          frame_w: scene.W,
          frame_h: scene.H,
          fire: scene.fire,
          smoke: scene.smoke,
          person: scene.person,
          stove: scene.stove,
        }),
      })
        .then((r) => r.json())
        .then((data) => updateTelemetryUI(data))
        .catch(() => {})
        .finally(() => { inFlight = false; });
    }

    simAnimId = requestAnimationFrame(simTick);
  }

  function startSimulator() {
    emptyOverlay.classList.add("hidden");
    if (simAnimId) cancelAnimationFrame(simAnimId);
    lastFrameTime = performance.now();
    simAnimId = requestAnimationFrame(simTick);
  }

  // =========================================================================
  // TAB 2 & 3: Frame Analysis (Upload Image/Video & Webcam)
  // =========================================================================
  async function sendCanvasFrame(sourceEl, srcW, srcH, personOverride) {
    if (inFlight) return;
    inFlight = true;
    try {
      // Draw clean frame onto offscreen canvas for inference
      const off = document.createElement("canvas");
      off.width = 640;
      off.height = 360;
      const octx = off.getContext("2d");
      octx.drawImage(sourceEl, 0, 0, off.width, off.height);
      const b64 = off.toDataURL("image/jpeg", 0.82);

      const res = await fetch("/api/analyze_frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: SESSION_ID,
          image: b64,
          t: (performance.now() - simStartMs) / 1000,
          person_override: personOverride,
          stove_roi: customStoveRoi,
        }),
      });
      const data = await res.json();
      if (!data.error) updateTelemetryUI(data);
    } catch (_) {
    } finally {
      inFlight = false;
    }
  }

  function uploadRenderLoop(now) {
    if (activeTab !== "upload") return;
    const dt = (now - lastFrameTime) / 1000;
    lastFrameTime = now;
    if (dt > 0) smoothedFps = 0.9 * smoothedFps + 0.1 * (1 / dt);
    document.getElementById("fps-readout").textContent = `${smoothedFps.toFixed(1)} FPS`;

    const personOverride = document.getElementById("upload-person-toggle").checked;
    if (uploadedIsVideo && !hiddenVideo.paused && !hiddenVideo.ended) {
      ctx.drawImage(hiddenVideo, 0, 0, canvas.width, canvas.height);
      if (now - lastAnalyzeMs > 240) {
        lastAnalyzeMs = now;
        sendCanvasFrame(hiddenVideo, hiddenVideo.videoWidth, hiddenVideo.videoHeight, personOverride);
      }
    } else if (uploadedImage) {
      ctx.drawImage(uploadedImage, 0, 0, canvas.width, canvas.height);
    }

    drawDetectionsAndHud(lastAnalysis, 640, 360);
    if (draggingRoi) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.strokeRect(
        draggingRoi.x0,
        draggingRoi.y0,
        draggingRoi.x1 - draggingRoi.x0,
        draggingRoi.y1 - draggingRoi.y0
      );
    }
    uploadAnimId = requestAnimationFrame(uploadRenderLoop);
  }

  function webcamRenderLoop(now) {
    if (activeTab !== "webcam" || !webcamStream) return;
    const dt = (now - lastFrameTime) / 1000;
    lastFrameTime = now;
    if (dt > 0) smoothedFps = 0.9 * smoothedFps + 0.1 * (1 / dt);
    document.getElementById("fps-readout").textContent = `${smoothedFps.toFixed(1)} FPS`;

    if (hiddenVideo.readyState >= 2) {
      ctx.drawImage(hiddenVideo, 0, 0, canvas.width, canvas.height);
      if (now - lastAnalyzeMs > 250) {
        lastAnalyzeMs = now;
        const personOn = document.getElementById("webcam-person-toggle").checked;
        sendCanvasFrame(hiddenVideo, 640, 360, personOn);
      }
      drawDetectionsAndHud(lastAnalysis, 640, 360);
    }
    webcamAnimId = requestAnimationFrame(webcamRenderLoop);
  }

  function stopAllMedia() {
    if (simAnimId) { cancelAnimationFrame(simAnimId); simAnimId = null; }
    if (uploadAnimId) { cancelAnimationFrame(uploadAnimId); uploadAnimId = null; }
    if (webcamAnimId) { cancelAnimationFrame(webcamAnimId); webcamAnimId = null; }
    hiddenVideo.pause();
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    document.getElementById("webcam-start-btn").disabled = false;
    document.getElementById("webcam-stop-btn").disabled = true;
  }

  // =========================================================================
  // UI Event Wiring
  // =========================================================================
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = btn.dataset.tab;
      if (target === activeTab) return;
      stopAllMedia();
      activeTab = target;

      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-controls").forEach((p) => {
        p.classList.toggle("active", p.dataset.tabPanel === target);
      });

      await resetBackendSession();
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (target === "simulator") {
        startSimulator();
      } else {
        emptyOverlay.classList.remove("hidden");
        if (target === "upload" && (uploadedImage || uploadedIsVideo)) {
          emptyOverlay.classList.add("hidden");
          uploadAnimId = requestAnimationFrame(uploadRenderLoop);
        }
      }
    });
  });

  document.querySelectorAll(".scenario-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      simScenario = btn.dataset.scenario;
      document.querySelectorAll(".scenario-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("sim-person-toggle").checked = SCENARIO_PRESETS[simScenario].person;
      await resetBackendSession();
    });
  });

  document.getElementById("sim-reset-btn").addEventListener("click", resetBackendSession);

  // Upload file input
  document.getElementById("media-upload-input").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    await resetBackendSession();
    emptyOverlay.classList.add("hidden");
    const url = URL.createObjectURL(file);
    const playBtn = document.getElementById("upload-play-btn");

    if (file.type.startsWith("video/")) {
      uploadedImage = null;
      uploadedIsVideo = true;
      hiddenVideo.src = url;
      hiddenVideo.loop = true;
      await hiddenVideo.play();
      playBtn.disabled = false;
      playBtn.textContent = "Pause";
    } else {
      uploadedIsVideo = false;
      playBtn.disabled = true;
      const img = new Image();
      img.onload = async () => {
        uploadedImage = img;
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        await sendCanvasFrame(img, img.width, img.height, document.getElementById("upload-person-toggle").checked);
      };
      img.src = url;
    }
    if (!uploadAnimId) uploadAnimId = requestAnimationFrame(uploadRenderLoop);
  });

  document.getElementById("upload-play-btn").addEventListener("click", () => {
    if (!uploadedIsVideo) return;
    const btn = document.getElementById("upload-play-btn");
    if (hiddenVideo.paused) {
      hiddenVideo.play();
      btn.textContent = "Pause";
    } else {
      hiddenVideo.pause();
      btn.textContent = "Play";
    }
  });

  document.getElementById("upload-person-toggle").addEventListener("change", () => {
    if (uploadedImage) {
      sendCanvasFrame(uploadedImage, uploadedImage.width, uploadedImage.height, document.getElementById("upload-person-toggle").checked);
    }
  });

  document.getElementById("reset-roi-btn").addEventListener("click", () => {
    customStoveRoi = null;
    if (uploadedImage) {
      sendCanvasFrame(uploadedImage, uploadedImage.width, uploadedImage.height, document.getElementById("upload-person-toggle").checked);
    }
  });

  // Drag Stove ROI on Upload Tab
  canvas.addEventListener("mousedown", (e) => {
    if (activeTab !== "upload") return;
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    draggingRoi = { x0: x, y0: y, x1: x, y1: y };
  });

  canvas.addEventListener("mousemove", (e) => {
    if (!draggingRoi) return;
    const rect = canvas.getBoundingClientRect();
    draggingRoi.x1 = ((e.clientX - rect.left) / rect.width) * canvas.width;
    draggingRoi.y1 = ((e.clientY - rect.top) / rect.height) * canvas.height;
  });

  window.addEventListener("mouseup", () => {
    if (!draggingRoi) return;
    const x1 = Math.min(draggingRoi.x0, draggingRoi.x1);
    const y1 = Math.min(draggingRoi.y0, draggingRoi.y1);
    const x2 = Math.max(draggingRoi.x0, draggingRoi.x1);
    const y2 = Math.max(draggingRoi.y0, draggingRoi.y1);
    draggingRoi = null;
    if (x2 - x1 > 18 && y2 - y1 > 18) {
      customStoveRoi = [Math.round(x1), Math.round(y1), Math.round(x2), Math.round(y2)];
      if (uploadedImage) {
        sendCanvasFrame(uploadedImage, uploadedImage.width, uploadedImage.height, document.getElementById("upload-person-toggle").checked);
      }
    }
  });

  // Webcam controls
  document.getElementById("webcam-start-btn").addEventListener("click", async () => {
    try {
      await resetBackendSession();
      webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 360 } },
        audio: false,
      });
      hiddenVideo.srcObject = webcamStream;
      await hiddenVideo.play();
      emptyOverlay.classList.add("hidden");
      document.getElementById("webcam-start-btn").disabled = true;
      document.getElementById("webcam-stop-btn").disabled = false;
      webcamAnimId = requestAnimationFrame(webcamRenderLoop);
    } catch (err) {
      emptyOverlay.textContent = "Could not access webcam: " + err.message;
      emptyOverlay.classList.remove("hidden");
    }
  });

  document.getElementById("webcam-stop-btn").addEventListener("click", () => {
    stopAllMedia();
    emptyOverlay.classList.remove("hidden");
  });

  // =========================================================================
  // Sandbox Sliders
  // =========================================================================
  const sbEls = {
    flame: document.getElementById("sb-flame"),
    smoke: document.getElementById("sb-smoke"),
    overlap: document.getElementById("sb-overlap"),
    growth: document.getElementById("sb-growth"),
    unattended: document.getElementById("sb-unattended"),
    person: document.getElementById("sb-person"),
  };

  async function evaluateSandbox() {
    document.getElementById("sb-flame-val").textContent = Number(sbEls.flame.value).toFixed(3);
    document.getElementById("sb-smoke-val").textContent = Number(sbEls.smoke.value).toFixed(3);
    document.getElementById("sb-overlap-val").textContent = Number(sbEls.overlap.value).toFixed(2);
    document.getElementById("sb-growth-val").textContent = Number(sbEls.growth.value).toFixed(3);
    document.getElementById("sb-unattended-val").textContent = `${sbEls.unattended.value}s`;

    try {
      const res = await fetch("/api/evaluate_features", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          flame_area: parseFloat(sbEls.flame.value),
          smoke_area: parseFloat(sbEls.smoke.value),
          stove_overlap: parseFloat(sbEls.overlap.value),
          growth: parseFloat(sbEls.growth.value),
          unattended_sec: parseFloat(sbEls.unattended.value),
          person: sbEls.person.checked ? 1 : 0,
        }),
      });
      const data = await res.json();
      const card = document.getElementById("sb-result-card");
      card.className = `severity-banner level-${data.level}`;
      document.getElementById("sb-level-tag").textContent = `L${data.level}`;
      document.getElementById("sb-score").textContent = Number(data.score).toFixed(1);
      document.getElementById("sb-level-name").textContent = data.level_name;
      document.getElementById("sb-action").textContent = data.action;
      document.getElementById("sb-model-used").textContent = data.model_used;
    } catch (_) {}
  }

  Object.values(sbEls).forEach((el) => el.addEventListener("input", evaluateSandbox));

  // Boot
  fetchStatus();
  evaluateSandbox();
  startSimulator();
})();
