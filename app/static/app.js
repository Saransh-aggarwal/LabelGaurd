const els = {
  standardSelect: document.getElementById("standardSelect"),
  categorySelect: document.getElementById("categorySelect"),
  modelSelect: document.getElementById("modelSelect"),
  quotaPill: document.getElementById("quotaPill"),
  quotaCount: document.getElementById("quotaCount"),
  byokStatus: document.getElementById("byokStatus"),
  wfStep1: document.getElementById("wfStep1"),
  wfStep2: document.getElementById("wfStep2"),
  wfStep3: document.getElementById("wfStep3"),
  fileInput: document.getElementById("fileInput"),
  inspectBtn: document.getElementById("inspectBtn"),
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
const ALLOWED_SEVERITIES = new Set(["critical", "upcoming", "recommended"]);
const ALLOWED_STATUSES = new Set(["present", "warning", "needs_review"]);
const ALLOWED_UPLOAD_MIMES = new Set(["image/jpeg", "image/png", "image/webp"]);
const MAX_CLIENT_FILE_BYTES = 20 * 1024 * 1024;
const INSPECT_TIMEOUT_MS = 65_000;

let rulebooks = [];
let currentReport = null;
let stagedBlob = null;
let previewObjectUrl = null;
let isInspecting = false;
let pinnedDetId = null;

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
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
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

  try {
    const [catRes, quotaRes] = await Promise.all([
      fetch("/api/categories"),
      fetch("/api/quota"),
    ]);
    if (!catRes.ok) {
      throw new Error(`Failed to load rulebooks (${catRes.status})`);
    }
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

    const models = catData.models || [];
    els.modelSelect.innerHTML = "";
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.label;
      els.modelSelect.appendChild(opt);
    }
    if (catData.default_model) {
      els.modelSelect.value = catData.default_model;
    }

    if (quotaRes.ok) {
      updateQuotaUI(await quotaRes.json());
    }

    const sampleParam = new URLSearchParams(window.location.search).get("sample");
    if (sampleParam) {
      const match = Array.from(document.querySelectorAll("[data-sample-id]")).find(
        (btn) => btn.dataset.sampleId === sampleParam
      );
      if (match) {
        await loadSampleButton(match);
      }
    }
  } catch (err) {
    setBanner(`Initialization error: ${err.message}`, "error");
  }
}

function validateSelectedFile(file) {
  if (!file) return false;
  const mime = (file.type || "").toLowerCase();
  if (mime && !ALLOWED_UPLOAD_MIMES.has(mime)) {
    setBanner("Unsupported file format. Please upload a JPEG, PNG, or WEBP image.", "error");
    return false;
  }
  if (!mime && !/\.(jpe?g|png|webp)$/i.test(file.name || "")) {
    setBanner("Unsupported file format. Please upload a JPEG, PNG, or WEBP image.", "error");
    return false;
  }
  if (file.size > MAX_CLIENT_FILE_BYTES) {
    setBanner("Image file exceeds 20 MB limit. Please select a smaller photo.", "error");
    return false;
  }
  return true;
}

async function compressImageForUpload(fileOrBlob) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(fileOrBlob);
    img.onload = () => {
      URL.revokeObjectURL(url);
      const maxDim = 1024;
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
        0.82
      );
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Could not read image"));
    };
    img.src = url;
  });
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function safeHttpUrl(rawUrl) {
  if (!rawUrl) return null;
  try {
    const parsed = new URL(String(rawUrl).trim());
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return parsed.href;
    }
  } catch {
    return null;
  }
  return null;
}

function showTooltipForElement(el) {
  const wrapW = els.imageWrapper.clientWidth;
  const wrapH = els.imageWrapper.clientHeight;
  if (!wrapW || !wrapH) return;

  els.hoverTooltip.innerHTML = `
    <strong>${escapeHtml(el.label)}</strong>
    <div class="tt-val">${escapeHtml(el.value)}</div>
    <div class="tt-meta">${escapeHtml(el.source)} · ${Math.round(el.confidence * 100)}% conf</div>
  `;
  els.hoverTooltip.classList.remove("hidden");

  const ttW = els.hoverTooltip.offsetWidth || 200;
  const ttH = els.hoverTooltip.offsetHeight || 64;
  const { bbox } = el;
  const boxLeft = (bbox.x1 / 1000) * wrapW;
  const boxTop = (bbox.y1 / 1000) * wrapH;
  const boxBottom = (bbox.y2 / 1000) * wrapH;

  const leftPx = Math.max(8, Math.min(wrapW - ttW - 8, boxLeft));
  let topPx = boxBottom + 6;
  if (topPx + ttH > wrapH - 8) {
    topPx = Math.max(8, boxTop - ttH - 6);
  }
  topPx = Math.max(8, Math.min(wrapH - ttH - 8, topPx));

  els.hoverTooltip.style.left = `${Math.round(leftPx)}px`;
  els.hoverTooltip.style.top = `${Math.round(topPx)}px`;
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

function renderReport(report) {
  currentReport = report;
  pinnedDetId = null;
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
      const safeSeverity = ALLOWED_SEVERITIES.has(m.severity) ? m.severity : "recommended";
      const card = document.createElement("div");
      card.className = `item-card missing-${safeSeverity}`;
      const badgeText = safeSeverity === "upcoming" && m.effective_date
        ? `upcoming · ${m.effective_date}`
        : safeSeverity;
      const safeUrl = safeHttpUrl(m.source_url);
      const srcLink = safeUrl
        ? ` <a href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer" class="source-link">Source ↗</a>`
        : "";
      card.innerHTML = `
        <div class="item-top">
          <strong>${escapeHtml(m.label)}</strong>
          <span class="badge badge-${safeSeverity}">${escapeHtml(badgeText)}</span>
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
    const safeStatus = ALLOWED_STATUSES.has(d.status) ? d.status : "needs_review";
    const bw = d.bbox.x2 - d.bbox.x1;
    const bh = d.bbox.y2 - d.bbox.y1;
    if (bw >= 10 && bh >= 10) {
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", d.bbox.x1);
      rect.setAttribute("y", d.bbox.y1);
      rect.setAttribute("width", bw);
      rect.setAttribute("height", bh);
      rect.setAttribute(
        "class",
        `bbox-rect status-${safeStatus} ${d.source === "opencv" ? "source-opencv" : ""}`
      );
      rect.dataset.id = d.id;
      rect.addEventListener("mouseenter", () => {
        if (!pinnedDetId) setActiveElement(d.id);
      });
      rect.addEventListener("mouseleave", () => {
        if (!pinnedDetId) setActiveElement(null);
      });
      rect.addEventListener("click", (e) => {
        e.stopPropagation();
        pinnedDetId = pinnedDetId === d.id ? null : d.id;
        if (pinnedDetId) switchTab("detected");
        setActiveElement(pinnedDetId);
      });
      els.overlaySvg.appendChild(rect);
    }

    const row = document.createElement("div");
    row.className = "item-card detected-row";
    row.dataset.id = d.id;
    const srcBadge =
      safeStatus === "warning" || safeStatus === "needs_review"
        ? "badge-warning"
        : d.source === "opencv" || d.source === "hybrid"
          ? "badge-opencv"
          : "badge-present";
    row.innerHTML = `
      <div class="item-top">
        <strong>${escapeHtml(d.label)}</strong>
        <span class="badge ${srcBadge}">${escapeHtml(d.source)} · ${Math.round(d.confidence * 100)}%</span>
      </div>
      <div class="item-val">${escapeHtml(d.value)}</div>
      ${d.note ? `<div class="item-sub">${escapeHtml(d.note)}</div>` : ""}
    `;
    row.addEventListener("mouseenter", () => {
      if (!pinnedDetId) setActiveElement(d.id);
    });
    row.addEventListener("mouseleave", () => {
      if (!pinnedDetId) setActiveElement(null);
    });
    row.addEventListener("click", () => {
      pinnedDetId = pinnedDetId === d.id ? null : d.id;
      setActiveElement(pinnedDetId);
      if (pinnedDetId && window.innerWidth <= 980) {
        document.querySelector(".pane-canvas")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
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

  if (window.innerWidth <= 980) {
    els.resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function setInspecting(locked) {
  isInspecting = locked;
  els.inspectBtn.disabled = locked || !stagedBlob;
  els.inspectBtn.classList.toggle("loading", locked);
  els.inspectBtn.textContent = locked ? "Inspecting..." : "Inspect Label";
  els.fileInput.disabled = locked;
  els.fileInput.closest(".upload-btn")?.classList.toggle("is-locked", locked);
  els.standardSelect.disabled = locked;
  els.categorySelect.disabled = locked;
  els.modelSelect.disabled = locked;
  els.quotaPill.disabled = locked;
  els.dropzone.classList.toggle("is-locked", locked);
  document.querySelectorAll(".sample-card").forEach((btn) => {
    btn.disabled = locked;
  });
}

function stageBlob(blob, labelName = "Label") {
  if (isInspecting) return;
  stagedBlob = blob;
  pinnedDetId = null;
  setWorkflowStep(1);
  els.dropzone.classList.add("has-image");
  els.emptyState.classList.add("hidden");
  els.imageWrapper.classList.remove("hidden");
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(blob);
  els.previewImg.src = previewObjectUrl;
  els.overlaySvg.innerHTML = "";
  els.hoverTooltip.classList.add("hidden");
  els.inspectBtn.disabled = false;
  setBanner(`${labelName} ready — select Standard & Category, then click Inspect Label.`, "");
}

async function runInspection() {
  if (isInspecting || !stagedBlob) return;
  const selectedModel = els.modelSelect.value;
  const selectedModelLabel = els.modelSelect.selectedOptions[0]?.textContent || "AI";
  setInspecting(true);
  setWorkflowStep(2);
  setBanner(`Detecting regions with OpenCV and auditing with ${selectedModelLabel}...`, "loading");

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), INSPECT_TIMEOUT_MS);

  try {
    const compressed = await compressImageForUpload(stagedBlob);
    setWorkflowStep(3);
    const form = new FormData();
    form.append("file", compressed, "label.jpg");
    form.append("standard", els.standardSelect.value);
    form.append("category", els.categorySelect.value);
    if (selectedModel) form.append("model", selectedModel);

    const headers = {};
    const byok = getByokKey();
    if (byok) headers["X-Gemini-Api-Key"] = byok;

    const res = await fetch("/api/inspect", {
      method: "POST",
      body: form,
      headers,
      signal: controller.signal,
    });
    const rawText = await res.text();
    let data = null;
    try {
      data = rawText ? JSON.parse(rawText) : null;
    } catch {
      data = null;
    }

    if (res.status === 402 && data) {
      updateQuotaUI(data.quota);
      setWorkflowStep(1);
      setBanner("Free 3-try limit reached. Enter your Gemini API key to continue.", "error");
      openByokModal("Your 3 free inspections are used. Paste your own Gemini API key to continue.");
      return;
    }
    if (data?.code === "SERVER_QUOTA_EXHAUSTED") {
      setWorkflowStep(1);
      setBanner(data.detail || "Server free-tier token limit reached. Enter your own Gemini API key.", "error");
      openByokModal(
        "The server's free-tier token limit is temporarily exhausted. Paste your own free Gemini API key (from aistudio.google.com) to continue immediately."
      );
      return;
    }
    if (data?.code === "INVALID_API_KEY") {
      setWorkflowStep(1);
      setBanner(data.detail || "Invalid Gemini API key.", "error");
      openByokModal("Your Gemini API key was rejected as invalid. Please check or replace it.");
      return;
    }
    if (data?.code === "BYOK_RATE_LIMITED") {
      setWorkflowStep(1);
      setBanner(data.detail || "Your Gemini API key hit its rate limit. Wait a minute or switch keys.", "error");
      return;
    }
    if (!res.ok || !data) {
      setWorkflowStep(1);
      let msg = data?.detail;
      if (!msg) {
        if (res.status === 504) {
          msg = "Server timed out (504). The free-tier AI model is busy — please click Inspect Label again.";
        } else if (res.status === 503) {
          msg = "AI model is temporarily overloaded (503). Please try again in a few seconds.";
        } else {
          msg = `Server error (${res.status}). Please try again.`;
        }
      }
      if (res.status >= 500 && data?.request_id) {
        msg = `${msg} (Ref: ${data.request_id})`;
      }
      setBanner(msg, "error");
      return;
    }

    setBanner("");
    renderReport(data);
  } catch (err) {
    setWorkflowStep(1);
    if (err.name === "AbortError") {
      setBanner(
        "Request timed out waiting for the AI model. Click Inspect Label again or try Gemini 3.5 Flash-Lite.",
        "error"
      );
    } else {
      setBanner(`Error: ${err.message}`, "error");
    }
  } finally {
    clearTimeout(timeoutId);
    setInspecting(false);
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

els.inspectBtn.addEventListener("click", runInspection);
els.standardSelect.addEventListener("change", populateCategories);
els.fileInput.addEventListener("change", (e) => {
  if (isInspecting) return;
  document.querySelectorAll(".sample-card").forEach((b) => b.classList.remove("active"));
  const file = e.target.files?.[0];
  if (file && validateSelectedFile(file)) {
    stageBlob(file, file.name);
  }
  els.fileInput.value = "";
});

els.dropzone.addEventListener("click", () => {
  if (!stagedBlob && !isInspecting) {
    els.fileInput.click();
  }
});
els.dropzone.addEventListener("dragover", (e) => {
  if (isInspecting) return;
  e.preventDefault();
  els.dropzone.classList.add("dragover");
});
els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
els.dropzone.addEventListener("drop", (e) => {
  if (isInspecting) return;
  e.preventDefault();
  els.dropzone.classList.remove("dragover");
  document.querySelectorAll(".sample-card").forEach((b) => b.classList.remove("active"));
  const file = e.dataTransfer.files?.[0];
  if (file && validateSelectedFile(file)) {
    stageBlob(file, file.name);
  }
});

els.imageWrapper.addEventListener("click", (e) => {
  if (!e.target.closest(".bbox-rect") && pinnedDetId) {
    pinnedDetId = null;
    setActiveElement(null);
  }
});

async function loadSampleButton(btn) {
  if (isInspecting) return;
  document.querySelectorAll(".sample-card").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  els.standardSelect.value = btn.dataset.std;
  populateCategories();
  els.categorySelect.value = btn.dataset.cat;
  try {
    const res = await fetch(btn.dataset.sample);
    if (!res.ok) {
      throw new Error(`Could not load sample (${res.status})`);
    }
    const blob = await res.blob();
    const title = btn.querySelector("strong")?.textContent || "Sample";
    stageBlob(blob, title);
  } catch (err) {
    setBanner(`Failed to load sample: ${err.message}`, "error");
  }
}

document.querySelectorAll("[data-sample]").forEach((btn) => {
  btn.addEventListener("click", () => loadSampleButton(btn));
});

els.quotaPill.addEventListener("click", () => openByokModal());
els.closeModalBtn.addEventListener("click", () => els.byokModal.classList.add("hidden"));
els.byokModal.addEventListener("click", (e) => {
  if (e.target === els.byokModal) els.byokModal.classList.add("hidden");
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !els.byokModal.classList.contains("hidden")) {
    els.byokModal.classList.add("hidden");
  }
});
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
