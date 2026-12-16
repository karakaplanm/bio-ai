(function () {
  const BASES = ["A", "T", "G", "C"];
  const NUM_SEQUENCES = 10;

  const state = {
    length: 50,
    seed: 2026,
    matrixMode: "sim", // "sim" | "dist" | "both"
    sequences: [],
    metrics: [],
    distMatrix: [],
    simMatrix: [],
    selectedA: 0,
    selectedB: 1,
    gcBarsMeta: [],
    baseBarsMeta: [],
    heatmapMeta: []
  };

  // Mulberry32 deterministic PRNG so seeded runs are reproducible
  function createRng(seed) {
    let a = (Number(seed) >>> 0) || 1;
    return function () {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function generateRandomDNA(length, rng) {
    let seq = "";
    for (let i = 0; i < length; i++) {
      seq += BASES[Math.floor(rng() * 4)];
    }
    return seq;
  }

  function analyzeSequence(id, seq) {
    const counts = { A: 0, T: 0, G: 0, C: 0 };
    for (let i = 0; i < seq.length; i++) {
      counts[seq[i]]++;
    }
    const gcCount = counts.G + counts.C;
    const atCount = counts.A + counts.T;
    const gcRatio = (gcCount / seq.length) * 100;
    const atRatio = (atCount / seq.length) * 100;
    return { id, seq, length: seq.length, counts, gcCount, atCount, gcRatio, atRatio };
  }

  function hammingDistance(s1, s2) {
    let diff = 0;
    for (let i = 0; i < s1.length; i++) {
      if (s1[i] !== s2[i]) diff++;
    }
    return diff;
  }

  function computeDataset() {
    const lenInput = document.getElementById("seqLength");
    const seedInput = document.getElementById("seedInput");
    state.length = Math.max(10, Math.min(200, parseInt(lenInput.value, 10) || 50));
    lenInput.value = state.length;
    state.seed = parseInt(seedInput.value, 10);
    if (Number.isNaN(state.seed)) {
      state.seed = 2026;
      seedInput.value = 2026;
    }

    const rng = createRng(state.seed);
    state.sequences = [];
    state.metrics = [];

    for (let i = 0; i < NUM_SEQUENCES; i++) {
      const id = `DNA-${String(i + 1).padStart(2, "0")}`;
      const seq = generateRandomDNA(state.length, rng);
      state.sequences.push(seq);
      state.metrics.push(analyzeSequence(id, seq));
    }

    state.distMatrix = Array.from({ length: NUM_SEQUENCES }, () => Array(NUM_SEQUENCES).fill(0));
    state.simMatrix = Array.from({ length: NUM_SEQUENCES }, () => Array(NUM_SEQUENCES).fill(100));

    for (let i = 0; i < NUM_SEQUENCES; i++) {
      for (let j = i + 1; j < NUM_SEQUENCES; j++) {
        const d = hammingDistance(state.sequences[i], state.sequences[j]);
        const sim = ((state.length - d) / state.length) * 100;
        state.distMatrix[i][j] = d;
        state.distMatrix[j][i] = d;
        state.simMatrix[i][j] = sim;
        state.simMatrix[j][i] = sim;
      }
    }
  }

  function getSummaryStats() {
    const gcValues = state.metrics.map(m => m.gcRatio);
    const meanGc = gcValues.reduce((a, b) => a + b, 0) / gcValues.length;
    const stdGc = Math.sqrt(gcValues.reduce((acc, v) => acc + Math.pow(v - meanGc, 2), 0) / gcValues.length);

    let maxGc = state.metrics[0];
    let minGc = state.metrics[0];
    for (const m of state.metrics) {
      if (m.gcRatio > maxGc.gcRatio) maxGc = m;
      if (m.gcRatio < minGc.gcRatio) minGc = m;
    }

    let simSum = 0;
    let pairCount = 0;
    let bestPair = { i: 0, j: 1, sim: -1, dist: state.length };
    let worstPair = { i: 0, j: 1, sim: 101, dist: 0 };

    for (let i = 0; i < NUM_SEQUENCES; i++) {
      for (let j = i + 1; j < NUM_SEQUENCES; j++) {
        const sim = state.simMatrix[i][j];
        const dist = state.distMatrix[i][j];
        simSum += sim;
        pairCount++;
        if (sim > bestPair.sim) bestPair = { i, j, sim, dist };
        if (sim < worstPair.sim) worstPair = { i, j, sim, dist };
      }
    }

    return {
      meanGc,
      stdGc,
      maxGc,
      minGc,
      meanSim: simSum / pairCount,
      bestPair,
      worstPair
    };
  }

  function renderKPIs(stats) {
    const grid = document.getElementById("kpiGrid");
    grid.innerHTML = `
      <div class="kpi-card" style="--kpi-color: #38bdf8;">
        <div class="kpi-label">Generated DNA Sequences</div>
        <div class="kpi-value">${NUM_SEQUENCES} Sequences</div>
        <div class="kpi-sub">${state.length} bp each (Seed: ${state.seed})</div>
      </div>
      <div class="kpi-card" style="--kpi-color: #6366f1;">
        <div class="kpi-label">Mean GC Content</div>
        <div class="kpi-value">${stats.meanGc.toFixed(2)}%</div>
        <div class="kpi-sub">Std. Dev: ±${stats.stdGc.toFixed(2)}% (Theoretical: 50.0%)</div>
      </div>
      <div class="kpi-card" style="--kpi-color: #10b981;">
        <div class="kpi-label">Highest / Lowest GC</div>
        <div class="kpi-value">${stats.maxGc.gcRatio.toFixed(1)}% / ${stats.minGc.gcRatio.toFixed(1)}%</div>
        <div class="kpi-sub">Max: ${stats.maxGc.id} • Min: ${stats.minGc.id}</div>
      </div>
      <div class="kpi-card" style="--kpi-color: #f59e0b;">
        <div class="kpi-label">Mean Hamming Similarity</div>
        <div class="kpi-value">${stats.meanSim.toFixed(2)}%</div>
        <div class="kpi-sub">Most similar: ${state.metrics[stats.bestPair.i].id} & ${state.metrics[stats.bestPair.j].id} (${stats.bestPair.sim.toFixed(1)}%)</div>
      </div>
    `;
  }

  function colorizeDna(seq) {
    let html = "";
    for (let i = 0; i < seq.length; i++) {
      const ch = seq[i];
      html += `<span class="b-${ch}">${ch}</span>`;
    }
    return html;
  }

  function renderSeqTable() {
    const tbody = document.querySelector("#seqTable tbody");
    tbody.innerHTML = state.metrics.map(m => `
      <tr>
        <td class="seq-id">${m.id}</td>
        <td class="dna-seq-cell" title="${m.seq}">${colorizeDna(m.seq)}</td>
        <td>${m.length} bp</td>
        <td><span class="b-A">${m.counts.A}</span></td>
        <td><span class="b-T">${m.counts.T}</span></td>
        <td><span class="b-G">${m.counts.G}</span></td>
        <td><span class="b-C">${m.counts.C}</span></td>
        <td>${m.gcCount}</td>
        <td>
          <div class="gc-bar-inline">
            <div class="gc-track"><div class="gc-fill" style="width: ${m.gcRatio.toFixed(1)}%;"></div></div>
            <strong>${m.gcRatio.toFixed(1)}%</strong>
          </div>
        </td>
        <td>${m.atRatio.toFixed(1)}%</td>
      </tr>
    `).join("");
  }

  function simToColor(sim) {
    const t = Math.max(0, Math.min(1, (sim - 10) / 50));
    const r = Math.round(18 + t * (16 - 18) + Math.pow(t, 2) * 230);
    const g = Math.round(45 + t * 145);
    const b = Math.round(95 + (1 - t) * 70 - t * 35);
    return `rgb(${Math.min(255, r)}, ${Math.min(255, g)}, ${Math.max(30, b)})`;
  }

  function renderMatrixTable(stats) {
    const table = document.getElementById("matrixTable");
    let html = "<thead><tr><th>Sequence</th>";
    for (let j = 0; j < NUM_SEQUENCES; j++) {
      html += `<th>${state.metrics[j].id}</th>`;
    }
    html += "</tr></thead><tbody>";

    for (let i = 0; i < NUM_SEQUENCES; i++) {
      html += `<tr><th style="text-align:center;">${state.metrics[i].id}</th>`;
      for (let j = 0; j < NUM_SEQUENCES; j++) {
        const sim = state.simMatrix[i][j];
        const dist = state.distMatrix[i][j];
        const isDiag = i === j;
        const isBest = !isDiag && ((i === stats.bestPair.i && j === stats.bestPair.j) || (i === stats.bestPair.j && j === stats.bestPair.i));

        let label = "";
        if (state.matrixMode === "sim") label = `${sim.toFixed(1)}%`;
        else if (state.matrixMode === "dist") label = `${dist}`;
        else label = `${sim.toFixed(0)}% (${dist})`;

        const bgStyle = isDiag ? "" : `background-color: ${simToColor(sim)}; color: #f8fafc;`;
        const borderStyle = isBest ? "box-shadow: inset 0 0 0 2px #fbbf24;" : "";

        html += `<td class="matrix-cell ${isDiag ? "matrix-diag" : ""}"
                     style="${bgStyle} ${borderStyle}"
                     data-i="${i}" data-j="${j}"
                     title="${state.metrics[i].id} vs ${state.metrics[j].id}: Similarity ${sim.toFixed(1)}%, Hamming Distance d_H=${dist}">
                   ${label}${isBest ? " ★" : ""}
                 </td>`;
      }
      html += "</tr>";
    }
    html += "</tbody>";
    table.innerHTML = html;

    table.querySelectorAll("td.matrix-cell").forEach(td => {
      td.addEventListener("click", () => {
        state.selectedA = parseInt(td.dataset.i, 10);
        state.selectedB = parseInt(td.dataset.j, 10);
        document.getElementById("selSeqA").value = state.selectedA;
        document.getElementById("selSeqB").value = state.selectedB;
        renderAlignment();
      });
    });
  }

  function populateAlignmentSelectors(stats) {
    const selA = document.getElementById("selSeqA");
    const selB = document.getElementById("selSeqB");
    const opts = state.metrics.map((m, idx) => `<option value="${idx}">${m.id} (GC: ${m.gcRatio.toFixed(1)}%)</option>`).join("");
    selA.innerHTML = opts;
    selB.innerHTML = opts;
    state.selectedA = stats.bestPair.i;
    state.selectedB = stats.bestPair.j;
    selA.value = state.selectedA;
    selB.value = state.selectedB;
  }

  function renderAlignment() {
    const i = state.selectedA;
    const j = state.selectedB;
    const s1 = state.sequences[i];
    const s2 = state.sequences[j];
    const dist = state.distMatrix[i][j];
    const matches = state.length - dist;
    const sim = state.simMatrix[i][j];

    document.getElementById("alignStats").innerHTML = `
      <strong>Matching Bases:</strong> <span style="color:#34d399">${matches}/${state.length}</span> &nbsp;|&nbsp;
      <strong>Hamming Distance (d<sub>H</sub>):</strong> <span style="color:#fb7185">${dist}</span> &nbsp;|&nbsp;
      <strong>Hamming Similarity:</strong> <span style="color:#38bdf8">${sim.toFixed(2)}%</span>
    `;

    let mid = "";
    for (let k = 0; k < state.length; k++) {
      if (s1[k] === s2[k]) mid += `<span class="m-match">|</span>`;
      else mid += `<span class="m-diff">×</span>`;
    }

    document.getElementById("alignmentBox").innerHTML = `
      <div class="align-row"><span class="align-label">${state.metrics[i].id}:</span><span>${colorizeDna(s1)}</span></div>
      <div class="align-row"><span class="align-label">Match:</span><span>${mid}</span></div>
      <div class="align-row"><span class="align-label">${state.metrics[j].id}:</span><span>${colorizeDna(s2)}</span></div>
    `;
  }

  function setupCanvas(canvas, w, h) {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  function drawGcChart(stats) {
    const canvas = document.getElementById("gcChart");
    const W = 660, H = 380;
    const ctx = setupCanvas(canvas, W, H);
    const pad = { top: 44, right: 24, bottom: 52, left: 54 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, W, H);

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 14px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`DNA Sequence GC Content (%) (Seed: ${state.seed}, L=${state.length} bp)`, pad.left, 22);

    ctx.font = "11.5px Segoe UI, sans-serif";
    ctx.textAlign = "right";
    for (let yVal = 0; yVal <= 100; yVal += 20) {
      const y = pad.top + plotH - (yVal / 100) * plotH;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(W - pad.right, y);
      ctx.stroke();

      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`${yVal}%`, pad.left - 8, y + 4);
    }

    state.gcBarsMeta = [];
    const slotW = plotW / NUM_SEQUENCES;
    const barW = slotW * 0.62;

    state.metrics.forEach((m, idx) => {
      const x = pad.left + idx * slotW + (slotW - barW) / 2;
      const barH = (m.gcRatio / 100) * plotH;
      const y = pad.top + plotH - barH;

      const grad = ctx.createLinearGradient(0, y, 0, pad.top + plotH);
      if (m.gcRatio >= stats.meanGc) {
        grad.addColorStop(0, "#38bdf8");
        grad.addColorStop(1, "#6366f1");
      } else {
        grad.addColorStop(0, "#2dd4bf");
        grad.addColorStop(1, "#0284c7");
      }

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.roundRect(x, y, barW, barH, [6, 6, 0, 0]);
      ctx.fill();

      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 11.5px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`${m.gcRatio.toFixed(1)}%`, x + barW / 2, y - 6);

      ctx.fillStyle = "#cbd5e1";
      ctx.font = "11px Segoe UI, sans-serif";
      ctx.fillText(m.id, x + barW / 2, pad.top + plotH + 20);

      state.gcBarsMeta.push({ x, y, w: barW, h: barH, metric: m });
    });

    const meanY = pad.top + plotH - (stats.meanGc / 100) * plotH;
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(pad.left, meanY);
    ctx.lineTo(W - pad.right, meanY);
    ctx.stroke();
    ctx.restore();

    const legendX = W - pad.right - 156;
    const legendY = 18;
    ctx.save();
    ctx.setLineDash([5, 3]);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(legendX, legendY);
    ctx.lineTo(legendX + 24, legendY);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#fbbf24";
    ctx.font = "bold 11.5px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`Mean GC: ${stats.meanGc.toFixed(2)}%`, legendX + 30, legendY + 4);
  }

  function drawBaseChart() {
    const canvas = document.getElementById("baseChart");
    const W = 660, H = 380;
    const ctx = setupCanvas(canvas, W, H);
    const pad = { top: 48, right: 24, bottom: 52, left: 54 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, W, H);

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 14px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Nucleotide Composition: A, T, G, C (%)", pad.left, 22);

    const baseColors = [
      { key: "A", color: "#10b981" },
      { key: "T", color: "#f59e0b" },
      { key: "G", color: "#6366f1" },
      { key: "C", color: "#06b6d4" }
    ];
    let lx = W - pad.right - 210;
    baseColors.forEach(bc => {
      ctx.fillStyle = bc.color;
      ctx.fillRect(lx, 12, 12, 12);
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "bold 12px Segoe UI, sans-serif";
      ctx.fillText(bc.key, lx + 16, 22);
      lx += 52;
    });

    ctx.font = "11.5px Segoe UI, sans-serif";
    ctx.textAlign = "right";
    for (let yVal = 0; yVal <= 100; yVal += 25) {
      const y = pad.top + plotH - (yVal / 100) * plotH;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(W - pad.right, y);
      ctx.stroke();
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`${yVal}%`, pad.left - 8, y + 4);
    }

    state.baseBarsMeta = [];
    const slotW = plotW / NUM_SEQUENCES;
    const barW = slotW * 0.62;

    state.metrics.forEach((m, idx) => {
      const x = pad.left + idx * slotW + (slotW - barW) / 2;
      let currentY = pad.top + plotH;

      baseColors.forEach(bc => {
        const pct = (m.counts[bc.key] / m.length) * 100;
        const segH = (pct / 100) * plotH;
        currentY -= segH;

        ctx.fillStyle = bc.color;
        ctx.fillRect(x, currentY, barW, segH);

        if (segH > 16) {
          ctx.fillStyle = "#081226";
          ctx.font = "bold 10.5px Segoe UI, sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(`${Math.round(pct)}%`, x + barW / 2, currentY + segH / 2 + 4);
        }
      });

      ctx.fillStyle = "#cbd5e1";
      ctx.font = "11px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(m.id, x + barW / 2, pad.top + plotH + 20);

      state.baseBarsMeta.push({ x, y: pad.top, w: barW, h: plotH, metric: m });
    });
  }

  function drawHeatmap() {
    const canvas = document.getElementById("heatmapChart");
    const W = 780, H = 600;
    const ctx = setupCanvas(canvas, W, H);
    const pad = { top: 64, right: 110, bottom: 40, left: 90 };
    const size = Math.min(W - pad.left - pad.right, H - pad.top - pad.bottom);
    const cellSize = size / NUM_SEQUENCES;

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, W, H);

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 15px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`10 × 10 Hamming Similarity Matrix (%) — Seed: ${state.seed}`, pad.left, 26);

    state.heatmapMeta = [];

    for (let i = 0; i < NUM_SEQUENCES; i++) {
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "bold 11.5px Segoe UI, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(state.metrics[i].id, pad.left - 10, pad.top + i * cellSize + cellSize / 2 + 4);

      ctx.textAlign = "center";
      ctx.fillText(state.metrics[i].id, pad.left + i * cellSize + cellSize / 2, pad.top - 12);

      for (let j = 0; j < NUM_SEQUENCES; j++) {
        const x = pad.left + j * cellSize;
        const y = pad.top + i * cellSize;
        const sim = state.simMatrix[i][j];
        const dist = state.distMatrix[i][j];

        ctx.fillStyle = i === j ? "#1e293b" : simToColor(sim);
        ctx.fillRect(x + 1, y + 1, cellSize - 2, cellSize - 2);

        ctx.fillStyle = i === j ? "#94a3b8" : "#ffffff";
        ctx.font = "bold 11px Segoe UI, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(`${sim.toFixed(0)}%`, x + cellSize / 2, y + cellSize / 2 + 4);

        state.heatmapMeta.push({ x, y, w: cellSize, h: cellSize, i, j, sim, dist });
      }
    }

    const barX = pad.left + size + 28;
    const barW = 20;
    const barH = size;
    for (let py = 0; py < barH; py++) {
      const val = 60 - (py / barH) * 50;
      ctx.fillStyle = simToColor(val);
      ctx.fillRect(barX, pad.top + py, barW, 1.5);
    }
    ctx.strokeStyle = "#475569";
    ctx.strokeRect(barX, pad.top, barW, barH);

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("≥60%", barX + 26, pad.top + 10);
    ctx.fillText("35%", barX + 26, pad.top + barH / 2 + 4);
    ctx.fillText("≤10%", barX + 26, pad.top + barH);
    ctx.fillText("Similarity", barX - 4, pad.top - 12);
  }

  function attachCanvasTooltip(canvasId, handler) {
    const canvas = document.getElementById(canvasId);
    const tip = document.getElementById("tooltip");
    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const scaleX = (canvas.width / (window.devicePixelRatio || 1)) / rect.width;
      const scaleY = (canvas.height / (window.devicePixelRatio || 1)) / rect.height;
      const mx = (e.clientX - rect.left) * scaleX;
      const my = (e.clientY - rect.top) * scaleY;
      const content = handler(mx, my);
      if (content) {
        tip.innerHTML = content;
        tip.style.display = "block";
        tip.style.left = `${e.clientX + 14}px`;
        tip.style.top = `${e.clientY + 14}px`;
      } else {
        tip.style.display = "none";
      }
    });
    canvas.addEventListener("mouseleave", () => {
      tip.style.display = "none";
    });
  }

  function setupTooltips() {
    attachCanvasTooltip("gcChart", (mx, my) => {
      for (const b of state.gcBarsMeta) {
        if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) {
          const m = b.metric;
          return `<strong>${m.id}</strong><br>GC Content: <b>${m.gcRatio.toFixed(2)}%</b> (${m.gcCount}/${m.length})<br>AT Content: ${m.atRatio.toFixed(2)}%`;
        }
      }
      return null;
    });

    attachCanvasTooltip("baseChart", (mx, my) => {
      for (const b of state.baseBarsMeta) {
        if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) {
          const m = b.metric;
          return `<strong>${m.id}</strong><br>A: ${m.counts.A} • T: ${m.counts.T} • G: ${m.counts.G} • C: ${m.counts.C}`;
        }
      }
      return null;
    });

    attachCanvasTooltip("heatmapChart", (mx, my) => {
      for (const c of state.heatmapMeta) {
        if (mx >= c.x && mx <= c.x + c.w && my >= c.y && my <= c.y + c.h) {
          return `<strong>${state.metrics[c.i].id} ↔ ${state.metrics[c.j].id}</strong><br>Similarity: <b>${c.sim.toFixed(2)}%</b><br>Hamming Distance (d<sub>H</sub>): <b>${c.dist}</b> / ${state.length}`;
        }
      }
      return null;
    });
  }

  function downloadCanvasPng(canvasId, filename) {
    const canvas = document.getElementById(canvasId);
    const link = document.createElement("a");
    link.download = filename;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }

  function downloadCsv() {
    let csv = "Seq_ID,DNA_Sequence,Length_bp,A,T,G,C,GC_Count,GC_Content_Pct,AT_Content_Pct\n";
    state.metrics.forEach(m => {
      csv += `${m.id},${m.seq},${m.length},${m.counts.A},${m.counts.T},${m.counts.G},${m.counts.C},${m.gcCount},${m.gcRatio.toFixed(2)},${m.atRatio.toFixed(2)}\n`;
    });
    csv += "\nHamming_Similarity_Matrix_Pct\nSequence," + state.metrics.map(m => m.id).join(",") + "\n";
    for (let i = 0; i < NUM_SEQUENCES; i++) {
      csv += state.metrics[i].id + "," + state.simMatrix[i].map(v => v.toFixed(2)).join(",") + "\n";
    }
    const blob = new Blob(["\uFEFF" + csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `dna_analysis_seed_${state.seed}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  }

  function renderAll() {
    computeDataset();
    const stats = getSummaryStats();
    renderKPIs(stats);
    renderSeqTable();
    renderMatrixTable(stats);
    populateAlignmentSelectors(stats);
    renderAlignment();
    drawGcChart(stats);
    drawBaseChart();
    drawHeatmap();
  }

  document.getElementById("btnRandom").addEventListener("click", () => {
    const newSeed = Math.floor(1000 + Math.random() * 90000);
    document.getElementById("seedInput").value = newSeed;
    renderAll();
  });

  document.getElementById("btnApply").addEventListener("click", renderAll);

  document.getElementById("btnDefault").addEventListener("click", () => {
    document.getElementById("seqLength").value = 50;
    document.getElementById("seedInput").value = 2026;
    renderAll();
  });

  document.getElementById("btnCsv").addEventListener("click", downloadCsv);
  document.getElementById("dlGcPng").addEventListener("click", () => downloadCanvasPng("gcChart", "gc_content_chart.png"));
  document.getElementById("dlBasePng").addEventListener("click", () => downloadCanvasPng("baseChart", "nucleotide_distribution_chart.png"));
  document.getElementById("dlHeatmapPng").addEventListener("click", () => downloadCanvasPng("heatmapChart", "hamming_similarity_heatmap.png"));

  document.querySelectorAll(".toggle-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".toggle-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.matrixMode = btn.dataset.mode;
      renderMatrixTable(getSummaryStats());
    });
  });

  document.getElementById("selSeqA").addEventListener("change", (e) => {
    state.selectedA = parseInt(e.target.value, 10);
    renderAlignment();
  });

  document.getElementById("selSeqB").addEventListener("change", (e) => {
    state.selectedB = parseInt(e.target.value, 10);
    renderAlignment();
  });

  renderAll();
  setupTooltips();
})();
