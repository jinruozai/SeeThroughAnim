(() => {
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => Array.from(document.querySelectorAll(selector));

  const els = {
    apiKey: $("#apiKey"),
    saveKeyBtn: $("#saveKeyBtn"),
    serverLine: $("#serverLine"),
    clearBtn: $("#clearBtn"),
    dropzone: $("#dropzone"),
    imageInput: $("#imageInput"),
    fileName: $("#fileName"),
    fileMeta: $("#fileMeta"),
    maskPicker: $("#maskPicker"),
    maskInput: $("#maskInput"),
    modeButtons: $$(".mode-button"),
    runBtn: $("#runBtn"),
    runLabel: $("#runLabel"),
    profile: $("#profile"),
    removeBackground: $("#removeBackground"),
    resolution: $("#resolution"),
    resolutionDepth: $("#resolutionDepth"),
    steps: $("#steps"),
    seed: $("#seed"),
    partSalvage: $("#partSalvage"),
    inpaintOptions: $("#inpaintOptions"),
    inpaintEngine: $("#inpaintEngine"),
    inpaintRadius: $("#inpaintRadius"),
    inpaintStrength: $("#inpaintStrength"),
    inpaintPrompt: $("#inpaintPrompt"),
    negativePrompt: $("#negativePrompt"),
    balancedBtn: $("#balancedBtn"),
    previewStage: $("#previewStage"),
    sourcePreview: $("#sourcePreview"),
    statusDot: $("#statusDot"),
    jobTitle: $("#jobTitle"),
    jobDetail: $("#jobDetail"),
    progressBar: $("#progressBar"),
    resultPreview: $("#resultPreview"),
    refreshBtn: $("#refreshBtn"),
    downloadPsdBtn: $("#downloadPsdBtn"),
    downloadPreviewBtn: $("#downloadPreviewBtn"),
    downloadMetaBtn: $("#downloadMetaBtn"),
    downloadDiagBtn: $("#downloadDiagBtn"),
    partCount: $("#partCount"),
    partList: $("#partList"),
    partTemplate: $("#partTemplate"),
    clearHistoryBtn: $("#clearHistoryBtn"),
    historyList: $("#historyList"),
  };

  const labels = {
    psd: "生成 PSD",
    package: "生成打包文件",
    analyze: "分析语义",
    masks: "导出 Masks",
    "remove-bg": "去除背景",
    inpaint: "重绘区域",
  };

  const actionNames = {
    psd: "PSD",
    package: "打包",
    analyze: "分析",
    masks: "Masks",
    "remove-bg": "去背景",
    inpaint: "重绘",
  };

  const terminalStatuses = new Set(["succeeded", "failed", "cancelled"]);
  const imageKinds = new Set(["preview", "rebuilt_preview", "image"]);

  const state = {
    action: "psd",
    file: null,
    mask: null,
    sourceUrl: null,
    currentJobId: null,
    currentJob: null,
    pollTimer: null,
    busy: false,
    objectUrls: [],
    artifacts: {},
    history: loadHistory(),
  };

  function loadHistory() {
    try {
      return JSON.parse(localStorage.getItem("seeThroughHistory") || "[]");
    } catch {
      return [];
    }
  }

  function saveHistory() {
    localStorage.setItem("seeThroughHistory", JSON.stringify(state.history.slice(0, 12)));
  }

  function remember(jobId, status) {
    if (!jobId) return;
    const existing = state.history.filter((item) => item.jobId !== jobId);
    state.history = [
      {
        jobId,
        status: status || "queued",
        action: state.action,
        fileName: state.file?.name || "image",
        updatedAt: new Date().toLocaleString(),
      },
      ...existing,
    ].slice(0, 12);
    saveHistory();
    renderHistory();
  }

  function renderHistory() {
    els.historyList.innerHTML = "";
    if (!state.history.length) {
      els.historyList.innerHTML = '<span class="list-empty">暂无记录</span>';
      return;
    }
    state.history.forEach((item) => {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "history-item";
      row.innerHTML = `
        <div>
          <strong>${escapeHtml(actionNames[item.action] || item.action)} · ${escapeHtml(item.fileName)}</strong>
          <span>${escapeHtml(item.jobId)} · ${escapeHtml(item.updatedAt || "")}</span>
        </div>
        <span>${escapeHtml(item.status || "")}</span>
      `;
      row.addEventListener("click", () => loadExistingJob(item.jobId));
      els.historyList.appendChild(row);
    });
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function apiHeaders(extra = {}) {
    const key = els.apiKey.value.trim();
    return key
      ? { ...extra, Authorization: `Bearer ${key}`, "X-API-Key": key }
      : extra;
  }

  async function apiFetch(path, options = {}) {
    const headers = apiHeaders(options.headers || {});
    const response = await fetch(path, { ...options, headers });
    if (!response.ok) {
      let message = `${response.status} ${response.statusText}`;
      try {
        const payload = await response.json();
        message = payload?.error?.message || payload?.detail || message;
      } catch {
        message = (await response.text()) || message;
      }
      throw new Error(message);
    }
    return response;
  }

  async function apiJson(path, options = {}) {
    const payload = await (await apiFetch(path, options)).json();
    return payload && Object.hasOwn(payload, "data") ? payload.data : payload;
  }

  async function apiBlob(path) {
    return (await apiFetch(path)).blob();
  }

  function showToast(message) {
    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = message;
    document.body.appendChild(toast);
    window.setTimeout(() => toast.remove(), 3200);
  }

  function trackUrl(url) {
    state.objectUrls.push(url);
    return url;
  }

  function releaseUrls(keepSource = true) {
    const keep = keepSource ? state.sourceUrl : null;
    state.objectUrls = state.objectUrls.filter((url) => {
      if (url === keep) return true;
      URL.revokeObjectURL(url);
      return false;
    });
  }

  function setStatus(status, title, detail, progress = null) {
    els.statusDot.className = `status-dot ${status || ""}`.trim();
    els.jobTitle.textContent = title;
    els.jobDetail.textContent = detail || "";
    if (progress !== null) {
      els.progressBar.style.width = `${Math.max(0, Math.min(100, progress))}%`;
    }
  }

  function setBusy(value) {
    state.busy = value;
    els.runBtn.disabled = value;
    els.refreshBtn.disabled = value || !state.currentJobId;
    els.runLabel.textContent = value ? "处理中" : labels[state.action];
  }

  function resetResult() {
    releaseUrls(true);
    state.artifacts = {};
    els.resultPreview.innerHTML = "<span>暂无结果</span>";
    els.partList.innerHTML = "";
    els.partCount.textContent = "0";
    setDownloadState();
  }

  function setDownloadState() {
    const hasJob = Boolean(state.currentJobId);
    const hasPsd = Boolean(state.artifacts.psd);
    const hasImage = Boolean(state.artifacts.image);
    const hasPreview = Boolean(state.artifacts.preview);

    els.downloadPsdBtn.disabled = !(hasPsd || hasImage || state.artifacts.package);
    els.downloadPsdBtn.textContent = hasPsd ? "PSD" : hasImage ? "输出图" : state.artifacts.package ? "ZIP" : "PSD";
    els.downloadPreviewBtn.disabled = !hasPreview;
    els.downloadMetaBtn.disabled = !hasJob;
    els.downloadDiagBtn.disabled = !hasJob;
  }

  function updateAction(action) {
    state.action = action;
    els.modeButtons.forEach((button) => button.classList.toggle("active", button.dataset.action === action));
    els.runLabel.textContent = labels[action];
    els.maskPicker.classList.toggle("visible", action === "inpaint");
    els.inpaintOptions.classList.toggle("visible", action === "inpaint");
  }

  function imageMeta(file) {
    const sizeMb = file.size / 1024 / 1024;
    return `${file.type || "image"} · ${sizeMb.toFixed(sizeMb >= 10 ? 1 : 2)} MB`;
  }

  function setFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showToast("请选择图片文件");
      return;
    }
    if (state.sourceUrl) URL.revokeObjectURL(state.sourceUrl);
    state.file = file;
    state.sourceUrl = trackUrl(URL.createObjectURL(file));
    els.sourcePreview.src = state.sourceUrl;
    els.previewStage.classList.add("has-image");
    els.fileName.textContent = file.name;
    els.fileMeta.textContent = imageMeta(file);
    state.currentJobId = null;
    state.currentJob = null;
    resetResult();
    setStatus("", "已选择图片", "选择功能后启动任务", 0);
  }

  function clearAll() {
    stopPolling();
    releaseUrls(false);
    state.file = null;
    state.mask = null;
    state.sourceUrl = null;
    state.currentJobId = null;
    state.currentJob = null;
    state.artifacts = {};
    els.imageInput.value = "";
    els.maskInput.value = "";
    els.sourcePreview.removeAttribute("src");
    els.previewStage.classList.remove("has-image");
    els.fileName.textContent = "选择图片";
    els.fileMeta.textContent = "PNG / JPG / WebP";
    els.resultPreview.innerHTML = "<span>暂无结果</span>";
    els.partList.innerHTML = "";
    els.partCount.textContent = "0";
    setDownloadState();
    setStatus("", "未开始", "选择图片后启动任务", 0);
  }

  function commonForm() {
    const form = new FormData();
    form.append("file", state.file);
    form.append("profile", els.profile.value);
    form.append("remove_background", els.removeBackground.value);
    form.append("resolution", els.resolution.value);
    form.append("resolution_depth", els.resolutionDepth.value);
    form.append("steps", els.steps.value);
    form.append("seed", els.seed.value);
    form.append("experimental_part_salvage", els.partSalvage.checked ? "true" : "false");
    return form;
  }

  function backgroundForm() {
    const form = new FormData();
    form.append("file", state.file);
    form.append("mode", els.removeBackground.value === "none" ? "none" : els.removeBackground.value);
    return form;
  }

  function inpaintForm() {
    const form = new FormData();
    form.append("file", state.file);
    form.append("mask", state.mask);
    form.append("engine", els.inpaintEngine.value);
    form.append("algorithm", "telea");
    form.append("radius", els.inpaintRadius.value);
    form.append("threshold", "0");
    form.append("prompt", els.inpaintPrompt.value.trim());
    form.append("negative_prompt", els.negativePrompt.value.trim());
    form.append("seed", els.seed.value);
    form.append("strength", els.inpaintStrength.value);
    return form;
  }

  async function runAction() {
    if (!state.file) {
      showToast("先选择一张图片");
      return;
    }
    if (state.action === "inpaint" && !state.mask) {
      showToast("重绘需要再选择一张 mask");
      return;
    }

    stopPolling();
    resetResult();
    setBusy(true);
    setStatus("running", labels[state.action], "任务提交中", 8);

    try {
      if (state.action === "package") {
        await runPackage();
        return;
      }

      const endpoints = {
        psd: "/v1/quick/psd",
        analyze: "/v1/quick/analyze",
        masks: "/v1/quick/masks",
        "remove-bg": "/v1/quick/remove-background",
        inpaint: "/v1/quick/inpaint",
      };
      const forms = {
        psd: commonForm,
        analyze: commonForm,
        masks: commonForm,
        "remove-bg": backgroundForm,
        inpaint: inpaintForm,
      };

      const payload = await apiJson(endpoints[state.action], {
        method: "POST",
        body: forms[state.action](),
      });
      const jobId = payload.job_id || payload.job?.job_id;
      if (!jobId) throw new Error("服务端没有返回 job_id");
      state.currentJobId = jobId;
      remember(jobId, payload.status);
      setStatus("running", "任务已提交", jobId, 16);
      startPolling(jobId);
    } catch (error) {
      setBusy(false);
      setStatus("failed", "任务失败", error.message, 0);
      showToast(error.message);
    }
  }

  async function runPackage() {
    const form = commonForm();
    form.append("wait_timeout_s", "900");
    form.append("format", "package_zip");
    form.append("filename", `${baseName(state.file.name)}_see-through.zip`);
    setStatus("running", "正在生成打包文件", "这个快捷接口会等待任务完成", 24);
    const payload = await apiJson("/v1/quick/package", { method: "POST", body: form });
    const job = payload.job || payload;
    state.currentJobId = job.job_id || payload.job_id || null;
    state.currentJob = job;
    if (state.currentJobId) remember(state.currentJobId, payload.status || job.status);
    if (payload.export?.download_url || payload.download_url) {
      state.artifacts.package = {
        download_url: payload.export?.download_url || payload.download_url,
        filename: payload.export?.filename || `${baseName(state.file.name)}_see-through.zip`,
      };
    }
    if (state.currentJobId) {
      await loadJobOutputs(state.currentJobId);
    }
    const status = payload.status || job.status;
    setStatus(status === "succeeded" ? "succeeded" : "running", status === "succeeded" ? "打包完成" : "任务仍在运行", state.currentJobId || "", status === "succeeded" ? 100 : 66);
    setBusy(false);
    setDownloadState();
  }

  function baseName(name) {
    return String(name || "image").replace(/\.[^.]+$/, "");
  }

  function startPolling(jobId) {
    stopPolling();
    pollJob(jobId);
    state.pollTimer = window.setInterval(() => pollJob(jobId), 1600);
  }

  function stopPolling() {
    if (state.pollTimer) {
      window.clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function pollJob(jobId) {
    try {
      const job = await apiJson(`/v1/jobs/${encodeURIComponent(jobId)}`);
      state.currentJob = job;
      const status = job.status || "running";
      const progress = normalizeProgress(job.progress, status);
      remember(jobId, status);
      setStatus(
        dotStatus(status),
        statusText(status, job.stage),
        job.error?.message || job.stage || jobId,
        progress
      );
      if (terminalStatuses.has(status)) {
        stopPolling();
        setBusy(false);
        if (status === "succeeded") {
          await loadJobOutputs(jobId);
          showToast("任务完成");
        } else {
          showToast(job.error?.message || `任务${status}`);
        }
      }
    } catch (error) {
      stopPolling();
      setBusy(false);
      setStatus("failed", "轮询失败", error.message, 0);
      showToast(error.message);
    }
  }

  function normalizeProgress(value, status) {
    if (status === "succeeded") return 100;
    if (status === "failed" || status === "cancelled") return 100;
    const number = Number(value);
    if (Number.isFinite(number)) return number <= 1 ? number * 100 : number;
    if (status === "queued" || status === "created") return 14;
    if (status === "running") return 54;
    return 0;
  }

  function dotStatus(status) {
    if (status === "succeeded") return "succeeded";
    if (status === "failed" || status === "cancelled") return "failed";
    if (status === "running" || status === "queued" || status === "created") return "running";
    return "";
  }

  function statusText(status, stage) {
    if (status === "succeeded") return "任务完成";
    if (status === "failed") return "任务失败";
    if (status === "cancelled") return "任务已取消";
    if (status === "queued") return "排队中";
    if (status === "created") return "已创建";
    return stage || "处理中";
  }

  async function loadExistingJob(jobId) {
    if (!jobId) return;
    stopPolling();
    state.currentJobId = jobId;
    resetResult();
    setStatus("running", "读取任务", jobId, 12);
    try {
      const job = await apiJson(`/v1/jobs/${encodeURIComponent(jobId)}`);
      state.currentJob = job;
      const status = job.status || "unknown";
      setStatus(dotStatus(status), statusText(status, job.stage), job.stage || jobId, normalizeProgress(job.progress, status));
      if (status === "succeeded") await loadJobOutputs(jobId);
      if (!terminalStatuses.has(status)) startPolling(jobId);
    } catch (error) {
      setStatus("failed", "读取失败", error.message, 0);
      showToast(error.message);
    }
  }

  async function loadJobOutputs(jobId) {
    setDownloadState();
    const artifactsPayload = await apiJson(`/v1/jobs/${encodeURIComponent(jobId)}/artifacts`);
    const artifacts = artifactsPayload.artifacts || [];
    mapArtifacts(artifacts);
    await renderResultPreview();
    await renderParts(jobId);
    setDownloadState();
  }

  function mapArtifacts(artifacts) {
    const psd = artifacts.find((item) => ["psd", "rebuilt_psd", "depth_psd"].includes(item.kind));
    const preview = artifacts.find((item) => ["preview", "rebuilt_preview"].includes(item.kind));
    const image = artifacts.find((item) => {
      const kind = String(item.kind || "");
      return imageKinds.has(kind) || (String(item.mime_type || "").startsWith("image/") && !kind.startsWith("part_"));
    });
    const metadata = artifacts.find((item) => item.kind === "metadata");
    const diagnostics = artifacts.find((item) => item.kind === "diagnostics");

    state.artifacts = {
      ...state.artifacts,
      psd,
      preview: preview || image,
      image,
      metadata,
      diagnostics,
    };
  }

  async function renderResultPreview() {
    const artifact = state.artifacts.preview || state.artifacts.image;
    if (!artifact?.download_url) {
      els.resultPreview.innerHTML = "<span>暂无预览</span>";
      return;
    }
    try {
      const url = trackUrl(URL.createObjectURL(await apiBlob(artifact.download_url)));
      els.resultPreview.innerHTML = "";
      const img = document.createElement("img");
      img.src = url;
      img.alt = "结果预览";
      els.resultPreview.appendChild(img);
    } catch {
      els.resultPreview.innerHTML = "<span>预览加载失败</span>";
    }
  }

  async function renderParts(jobId) {
    els.partList.innerHTML = "";
    els.partCount.textContent = "0";
    try {
      const payload = await apiJson(`/v1/jobs/${encodeURIComponent(jobId)}/parts`);
      const parts = Array.isArray(payload) ? payload : payload.parts || payload.items || [];
      els.partCount.textContent = String(parts.length);
      if (!parts.length) {
        els.partList.innerHTML = '<span class="list-empty">暂无部件</span>';
        return;
      }
      for (const part of parts.slice(0, 24)) {
        els.partList.appendChild(await partNode(jobId, part));
      }
    } catch {
      els.partList.innerHTML = '<span class="list-empty">此任务没有部件列表</span>';
    }
  }

  async function partNode(jobId, part) {
    const node = els.partTemplate.content.firstElementChild.cloneNode(true);
    const img = node.querySelector("img");
    const title = node.querySelector("strong");
    const meta = node.querySelector("span");
    const partId = part.part_id || part.id || part.name;
    title.textContent = part.name || part.tag || partId || "part";
    meta.textContent = [part.tag, partId].filter(Boolean).join(" · ");
    if (partId) {
      try {
        const path = `/v1/jobs/${encodeURIComponent(jobId)}/parts/${encodeURIComponent(partId)}/cutout`;
        img.src = trackUrl(URL.createObjectURL(await apiBlob(path)));
      } catch {
        img.removeAttribute("src");
      }
    }
    return node;
  }

  async function downloadUrl(path, filename) {
    if (!path) return;
    const blob = await apiBlob(path);
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename || "";
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function downloadJson(data, filename) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function downloadMetadata(kind) {
    if (!state.currentJobId) return;
    const path = kind === "diagnostics"
      ? `/v1/jobs/${encodeURIComponent(state.currentJobId)}/diagnostics`
      : `/v1/jobs/${encodeURIComponent(state.currentJobId)}/metadata`;
    try {
      const payload = await apiJson(path);
      downloadJson(payload, `${state.currentJobId}_${kind}.json`);
    } catch (error) {
      showToast(error.message);
    }
  }

  async function checkServer() {
    try {
      await apiJson("/v1/health");
      els.serverLine.textContent = "服务可用";
    } catch {
      try {
        await apiJson("/health");
        els.serverLine.textContent = "服务可用";
      } catch {
        els.serverLine.textContent = "服务未连接";
      }
    }
  }

  function bindEvents() {
    els.apiKey.value = localStorage.getItem("seeThroughApiKey") || "";
    els.saveKeyBtn.addEventListener("click", () => {
      localStorage.setItem("seeThroughApiKey", els.apiKey.value.trim());
      showToast("API Key 已保存");
      checkServer();
    });

    els.imageInput.addEventListener("change", (event) => setFile(event.target.files?.[0]));
    els.maskInput.addEventListener("change", (event) => {
      state.mask = event.target.files?.[0] || null;
      if (state.mask) showToast(`Mask: ${state.mask.name}`);
    });

    ["dragenter", "dragover"].forEach((name) => {
      els.dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        els.dropzone.classList.add("dragging");
      });
    });
    ["dragleave", "drop"].forEach((name) => {
      els.dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        els.dropzone.classList.remove("dragging");
      });
    });
    els.dropzone.addEventListener("drop", (event) => setFile(event.dataTransfer.files?.[0]));

    els.modeButtons.forEach((button) => {
      button.addEventListener("click", () => updateAction(button.dataset.action));
    });
    els.runBtn.addEventListener("click", runAction);
    els.clearBtn.addEventListener("click", clearAll);
    els.refreshBtn.addEventListener("click", () => state.currentJobId && loadExistingJob(state.currentJobId));
    els.clearHistoryBtn.addEventListener("click", () => {
      state.history = [];
      saveHistory();
      renderHistory();
    });

    els.balancedBtn.addEventListener("click", () => {
      els.profile.value = "balanced";
      els.resolution.value = "1024";
      els.resolutionDepth.value = "720";
      els.steps.value = "30";
      els.seed.value = "42";
      els.partSalvage.checked = true;
    });

    els.downloadPsdBtn.addEventListener("click", async () => {
      try {
        const artifact = state.artifacts.psd || state.artifacts.image || state.artifacts.package;
        await downloadUrl(artifact?.download_url, artifact?.filename);
      } catch (error) {
        showToast(error.message);
      }
    });
    els.downloadPreviewBtn.addEventListener("click", async () => {
      try {
        await downloadUrl(state.artifacts.preview?.download_url, state.artifacts.preview?.filename);
      } catch (error) {
        showToast(error.message);
      }
    });
    els.downloadMetaBtn.addEventListener("click", () => downloadMetadata("metadata"));
    els.downloadDiagBtn.addEventListener("click", () => downloadMetadata("diagnostics"));
  }

  bindEvents();
  renderHistory();
  updateAction("psd");
  setDownloadState();
  setStatus("", "未开始", "选择图片后启动任务", 0);
  checkServer();
})();
