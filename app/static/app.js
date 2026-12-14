const els = {
  standardSelect: document.getElementById("standardSelect"),
  categorySelect: document.getElementById("categorySelect"),
  quotaPill: document.getElementById("quotaPill"),
  quotaCount: document.getElementById("quotaCount"),
  byokStatus: document.getElementById("byokStatus"),
  wfStep1: document.getElementById("wfStep1"),
  wfStep2: document.getElementById("wfStep2"),
  wfStep3: document.getElementById("wfStep3"),
  fileInput: document.getElementById("fileInput"),
  dropzone: document.getElementById("dropzone"),
  emptyState: document.getElementById("emptyState"),
  imageWrapper: document.getElementById("imageWrapper"),
  previewImg: document.getElementById("previewImg"),
  overlaySvg: document.getElementById("overlaySvg"),
  hoverTooltip: document.getElementById("hoverTooltip"),
  statusBanner: document.getElementById("statusBanner"),
  resultsEmpty: document.getElementById("resultsEmpty"),
  resultsPanel: document.getElementById("resultsPanel"),
  scoreMeta: document.getElementById("scoreMeta"),
  scoreTitle: document.getElementById("scoreTitle"),
  scoreBadge: document.getElementById("scoreBadge"),
  scoreBar: document.getElementById("scoreBar"),
  summaryText: document.getElementById("summaryText"),
  missingCount: document.getElementById("missingCount"),
  missingList: document.getElementById("missingList"),
  detectedCount: document.getElementById("detectedCount"),
  detectedList: document.getElementById("detectedList"),
  telemetryGrid: document.getElementById("telemetryGrid"),
  byokModal: document.getElementById("byokModal"),
  modalReason: document.getElementById("modalReason"),
  apiKeyInput: document.getElementById("apiKeyInput"),
  saveKeyBtn: document.getElementById("saveKeyBtn"),
  clearKeyBtn: document.getElementById("clearKeyBtn"),
  closeModalBtn: document.getElementById("closeModalBtn"),
};

const BYOK_STORAGE_KEY = "labelguard_gemini_api_key";
let rulebooks = [];
let currentReport = null;

function getByokKey() {
  return sessionStorage.getItem(BYOK_STORAGE_KEY) || "";
}

function updateByokButton() {
  const hasKey = Boolean(getByokKey());
  els.byokStatus.textContent = hasKey ? "API Key ✓" : "API Key";
}

function setWorkflowStep(stepNum, allDone = false) {
  const steps = [els.wfStep1, els.wfStep2, els.wfStep3];
  steps.forEach((el, idx) => {
    const n = idx + 1;
    el.classList.remove("active", "done");
    if (allDone || n < stepNum) {
      el.classList.add("done");
    } else if (n === stepNum) {
      el.classList.add("active");
    }
  });
}

function switchTab(tabName) {
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  ["missing", "detected", "pipeline"].forEach((name) => {
    document.getElementById(`tab-${name}`).classList.toggle("hidden", name !== tabName);
  });
}

function setBanner(msg, type = "") {
  if (!msg) {
    els.statusBanner.className = "status-banner hidden";
    els.statusBanner.textContent = "";
    return;
  }
  els.statusBanner.className = `status-banner ${type}`;
  els.statusBanner.textContent = msg;
}

function updateQuotaUI(q) {
  if (!q) return;
  els.quotaCount.textContent = `${q.remaining} / ${q.limit} free`;
}

function populateCategories() {
  const std = els.standardSelect.value;
  const filtered = rulebooks.filter((r) => r.standard_code === std);
  els.categorySelect.innerHTML = "";
  for (const r of filtered) {
    const opt = document.createElement("option");
    opt.value = r.category_code;
    opt.textContent = r.category;
    els.categorySelect.appendChild(opt);
  }
}

async function init() {
  updateByokButton();
  setWorkflowStep(1);

  const [catRes, quotaRes] = await Promise.all([
    fetch("/api/categories"),
    fetch("/api/quota"),
  ]);
  const catData = await catRes.json();
  rulebooks = catData.rulebooks || [];

  const standards = new Map();
  for (const r of rulebooks) {
    standards.set(r.standard_code, r.standard);
  }
  els.standardSelect.innerHTML = "";
  for (const [code, label] of standards.entries()) {
    const opt = document.createElement("option");
    opt.value = code;
    opt.textContent = label;
    els.standardSelect.appendChild(opt);
  }
  populateCategories();

  if (quotaRes.ok) {
    updateQuotaUI(await quotaRes.json());
  }

  const sampleParam = new URLSearchParams(window.location.search).get("sample");
  if (sampleParam) {
    const match = Array.from(document.querySelectorAll("[data-sample]")).find((btn) =>
      btn.dataset.sample.includes(sampleParam)
    );
    if (match) match.click();
  }
}

async function compressImageForUpload(fileOrBlob) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(fileOrBlob);
    img.onload = () => {
      URL.revokeObjectURL(url);
      const maxDim = 1600;
      let { width, height } = img;
      if (Math.max(width, height) > maxDim) {
        const scale = maxDim / Math.max(width, height);
        width = Math.round(width * scale);
        height = Math.round(height * scale);
      }
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, width, height);
      canvas.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error("Compression failed"))),
        "image/jpeg",
        0.88
      );
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Could not read image"));
    };
    img.src = url;
  });
}

function showTooltipForElement(el) {
  const { bbox } = el;
  const leftPct = Math.min(68, Math.max(2, (bbox.x1 / 1000) * 100));
  const topPct = Math.min(76, Math.max(2, (bbox.y2 / 1000) * 100 + 1.5));
  els.hoverTooltip.style.left = `${leftPct}%`;
  els.hoverTooltip.style.top = `${topPct}%`;
  els.hoverTooltip.innerHTML = `
    <strong>${escapeHtml(el.label)}</strong>
    <div class="tt-val">${escapeHtml(el.value)}</div>
    <div class="tt-meta">${escapeHtml(el.source)} · ${Math.round(el.confidence * 100)}% conf</div>
  `;
  els.hoverTooltip.classList.remove("hidden");
}

function setActiveElement(detId) {
  els.overlaySvg.querySelectorAll(".bbox-rect").forEach((rect) => {
    rect.classList.toggle("active", rect.dataset.id === detId);
  });
  els.detectedList.querySelectorAll(".detected-row").forEach((row) => {
    row.classList.toggle("active", row.dataset.id === detId);
  });
  if (!detId || !currentReport) {
    els.hoverTooltip.classList.add("hidden");
    return;
  }
  const el = currentReport.detected.find((d) => d.id === detId);
  if (el) showTooltipForElement(el);
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderReport(report) {
  currentReport = report;
  updateQuotaUI(report.quota);
  setWorkflowStep(3, true);

  els.resultsEmpty.classList.add("hidden");
  els.resultsPanel.classList.remove("hidden");

  els.scoreMeta.textContent = `${report.standard} · ${report.category}`;
  els.scoreTitle.textContent = `${report.essentials_found} / ${report.essentials_total} Essentials Present`;
  els.scoreBadge.textContent = `${report.score_pct}%`;
  const scoreColor =
    report.score_pct >= 80 ? "var(--green)" : report.score_pct >= 50 ? "var(--amber)" : "var(--red)";
  els.scoreBadge.style.color = scoreColor;
  els.scoreBar.style.width = `${report.score_pct}%`;
  els.scoreBar.style.background = scoreColor;
  els.summaryText.textContent = report.summary;

  // Missing list
  els.missingCount.textContent = report.missing.length;
  els.missingList.innerHTML = "";
  if (report.missing.length === 0) {
    els.missingList.innerHTML = `<div class="item-card">All essential and recommended elements found.</div>`;
  } else {
    for (const m of report.missing) {
      const card = document.createElement("div");
      card.className = `item-card missing-${m.severity}`;
      const badgeText = m.severity === "upcoming" && m.effective_date
        ? `upcoming · ${m.effective_date}`
        : m.severity;
      const srcLink = m.source_url
        ? ` <a href="${escapeHtml(m.source_url)}" target="_blank" rel="noopener noreferrer" style="color:var(--blue)">Source ↗</a>`
        : "";
      card.innerHTML = `
        <div class="item-top">
          <strong>${escapeHtml(m.label)}</strong>
          <span class="badge badge-${m.severity}">${escapeHtml(badgeText)}</span>
        </div>
        <div class="item-val">${escapeHtml(m.reason)}${srcLink}</div>
        <div class="item-sub">Fix: ${escapeHtml(m.fix_guidance)}</div>
      `;
      els.missingList.appendChild(card);
    }
  }

  // SVG overlay + Detected list
  els.overlaySvg.innerHTML = "";
  els.detectedList.innerHTML = "";
  els.detectedCount.textContent = report.detected.length;

  for (const d of report.detected) {
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", d.bbox.x1);
    rect.setAttribute("y", d.bbox.y1);
    rect.setAttribute("width", Math.max(4, d.bbox.x2 - d.bbox.x1));
    rect.setAttribute("height", Math.max(4, d.bbox.y2 - d.bbox.y1));
    rect.setAttribute(
      "class",
      `bbox-rect status-${d.status} ${d.source === "opencv" ? "source-opencv" : ""}`
    );
    rect.dataset.id = d.id;
    rect.addEventListener("mouseenter", () => setActiveElement(d.id));
    rect.addEventListener("mouseleave", () => setActiveElement(null));
    rect.addEventListener("click", () => {
      switchTab("detected");
      setActiveElement(d.id);
    });
    els.overlaySvg.appendChild(rect);

    const row = document.createElement("div");
    row.className = "item-card detected-row";
    row.dataset.id = d.id;
    const srcBadge = d.source === "opencv" || d.source === "hybrid" ? "badge-opencv" : "badge-present";
    row.innerHTML = `
      <div class="item-top">
        <strong>${escapeHtml(d.label)}</strong>
        <span class="badge ${srcBadge}">${escapeHtml(d.source)} · ${Math.round(d.confidence * 100)}%</span>
      </div>
      <div class="item-val">${escapeHtml(d.value)}</div>
      ${d.note ? `<div class="item-sub">${escapeHtml(d.note)}</div>` : ""}
    `;
    row.addEventListener("mouseenter", () => setActiveElement(d.id));
    row.addEventListener("mouseleave", () => setActiveElement(null));
    els.detectedList.appendChild(row);
  }

  // Pipeline tab
  const t = report.telemetry;
  const g = report.guardrails;
  const cells = [
    ["OpenCV SoM", `${t.cv_ms} ms (${t.som_regions_count ?? 0} regions)`],
    ["Model Inference", `${t.llm_ms} ms`],
    ["Model", t.model_used],
    ["Rulebook", `${t.rulebook_source ?? "bundled"}`],
    ["Cache / Escalated", `${t.cache_hit ? "Hit" : "Miss"} / ${t.escalated ? "Yes" : "No"}`],
    ["Tokens (In / Out)", `${t.input_tokens} / ${t.output_tokens}`],
    ["Blur Score", `${g.blur_score} (${g.is_blurry ? "Soft Blur" : "Sharp"})`],
    ["Grounding Downgrades", `${g.grounding_downgrades}`],
  ];
  els.telemetryGrid.innerHTML = cells
    .map(([k, v]) => `<div class="tel-cell"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`)
    .join("");

  const hasCriticalMissing = report.missing.some((m) => m.severity === "critical");
  switchTab(hasCriticalMissing ? "missing" : "detected");
}

async function inspectBlob(blob) {
  setWorkflowStep(2);
  setBanner("Detecting regions with OpenCV and auditing with Gemma 4...", "loading");
  els.emptyState.classList.add("hidden");
  els.imageWrapper.classList.remove("hidden");
  els.previewImg.src = URL.createObjectURL(blob);
  els.overlaySvg.innerHTML = "";
  els.hoverTooltip.classList.add("hidden");

  try {
    const compressed = await compressImageForUpload(blob);
    setWorkflowStep(3);
    const form = new FormData();
    form.append("file", compressed, "label.jpg");
    form.append("standard", els.standardSelect.value);
    form.append("category", els.categorySelect.value);

    const headers = {};
    const byok = getByokKey();
    if (byok) headers["X-Gemini-Api-Key"] = byok;

    const res = await fetch("/api/inspect", { method: "POST", body: form, headers });
    const data = await res.json();

    if (res.status === 402) {
      updateQuotaUI(data.quota);
      setWorkflowStep(1);
      setBanner("Free 3-try limit reached. Enter your Gemini API key to continue.", "error");
      openByokModal("Your 3 free inspections are used. Paste your own Gemini API key to continue.");
      return;
    }
    if (!res.ok) {
      setWorkflowStep(1);
      setBanner(data.detail || "Inspection failed.", "error");
      return;
    }

    setBanner("");
    renderReport(data);
  } catch (err) {
    setWorkflowStep(1);
    setBanner(`Error: ${err.message}`, "error");
  }
}

function openByokModal(reason) {
  if (reason) els.modalReason.textContent = reason;
  els.apiKeyInput.value = getByokKey();
  els.byokModal.classList.remove("hidden");
}

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

els.standardSelect.addEventListener("change", populateCategories);
els.fileInput.addEventListener("change", (e) => {
  document.querySelectorAll(".sample-card").forEach((b) => b.classList.remove("active"));
  if (e.target.files?.[0]) inspectBlob(e.target.files[0]);
});

els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("dragover");
});
els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("dragover");
  document.querySelectorAll(".sample-card").forEach((b) => b.classList.remove("active"));
  if (e.dataTransfer.files?.[0]) inspectBlob(e.dataTransfer.files[0]);
});

document.querySelectorAll("[data-sample]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll(".sample-card").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    els.standardSelect.value = btn.dataset.std;
    populateCategories();
    els.categorySelect.value = btn.dataset.cat;
    const res = await fetch(btn.dataset.sample);
    const blob = await res.blob();
    inspectBlob(blob);
  });
});

els.quotaPill.addEventListener("click", () => openByokModal());
els.closeModalBtn.addEventListener("click", () => els.byokModal.classList.add("hidden"));
els.saveKeyBtn.addEventListener("click", () => {
  const val = els.apiKeyInput.value.trim();
  if (val) sessionStorage.setItem(BYOK_STORAGE_KEY, val);
  updateByokButton();
  els.byokModal.classList.add("hidden");
});
els.clearKeyBtn.addEventListener("click", () => {
  sessionStorage.removeItem(BYOK_STORAGE_KEY);
  els.apiKeyInput.value = "";
  updateByokButton();
  els.byokModal.classList.add("hidden");
});

init();
