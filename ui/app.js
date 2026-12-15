/**
 * ui/app.js — Omni-AI Studio Frontend Controller (Gemini Web Polish, Vanilla JS)
 *
 * Features:
 *   - Local-only IndexedDB chat & media history (never synced to Colab or Drive).
 *   - Mid-stream Stop button: sends `turn_id` + AbortController, morphs circular
 *     Send button into Stop (■), aborts fetch & calls `POST /api/chat/cancel/{turn_id}`,
 *     preserving partial streamed text cleanly in the thread.
 *   - Live available CU balance & dollar value (`132.99 CU · $13.29 left`) + session burn,
 *     with detailed VRAM, Video Pre-Fetch, Idle Stop & Privacy audit in an anchored popover.
 *   - Dynamic Gemini-style Model & Pipeline `<select>` (`appearance: base-select` +
 *     `<selectedcontent>`) populated from `GET /api/host/config` and `GET /api/status`.
 *   - Safe DOM-based Markdown formatter (headings, lists, blockquotes, inline code,
 *     bold/italic, safe links, fenced code blocks with one-click Copy — zero `innerHTML`).
 *   - IME-safe Enter (`!e.isComposing && e.keyCode !== 229`), `field-sizing: content`
 *     fallback, and `closedby="any"` + top-layer exit transition fallbacks.
 */

(() => {
  "use strict";

  // -------------------------------------------------------------------------
  // Local IndexedDB Store (Browser-Only Persistence)
  // -------------------------------------------------------------------------
  const DB_NAME = "omni_ai_studio_local_v1";
  const STORE_THREADS = "threads";

  function openDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_THREADS)) {
          db.createObjectStore(STORE_THREADS, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function dbGetAllThreads() {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_THREADS, "readonly");
      const req = tx.objectStore(STORE_THREADS).getAll();
      req.onsuccess = () => {
        const list = (req.result || []).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
        resolve(list);
      };
      req.onerror = () => reject(req.error);
    });
  }

  async function dbSaveThread(thread) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_THREADS, "readwrite");
      tx.objectStore(STORE_THREADS).put(thread);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async function dbClearAllThreads() {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_THREADS, "readwrite");
      tx.objectStore(STORE_THREADS).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  // -------------------------------------------------------------------------
  // Application State
  // -------------------------------------------------------------------------
  const state = {
    threads: [],
    currentThreadId: null,
    quality: "Balanced",
    imagePipeline: "image_noctq_v4",
    webSearch: false,
    // Prompt enhancer (Gemma refines one-line prompts into full Qwen-Image PE descriptions)
    peRefine: localStorage.getItem("omni.peRefine") !== "0",
    peThink: localStorage.getItem("omni.peThink") !== "0",
    attachments: [],
    availableLoras: [],
    activeLoras: new Map(),
    modelsConfig: {},
    lastRemoteStatus: {},
    lastModelSelectSig: "",
    lastDiagnoseBrief: "",
    lastInstalledLoraEntry: null,
    isStreaming: false,
    activeTurnId: null,
    activeAbortController: null,
    cancelRequested: false,
    idleWarningShown: false,
  };

  const $ = (id) => document.getElementById(id);
  const studioShell = $("studioShell");
  const chatFeed = $("chatFeed");
  const welcomeHero = $("welcomeHero");
  const threadList = $("threadList");
  const chatForm = $("chatForm");
  const promptInput = $("promptInput");
  const growableWrap = $("growableWrap");
  const sendBtn = $("sendBtn");
  const attachmentStrip = $("attachmentStrip");
  const modelSelect = $("modelSelect");
  const diagnoseDialog = $("diagnoseDialog");
  const idleWarningDialog = $("idleWarningDialog");

  // -------------------------------------------------------------------------
  // DOM & Accessibility Helpers + Top-Layer Fallbacks
  // -------------------------------------------------------------------------
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function formatMMSS(totalSeconds) {
    const s = Math.max(0, Math.floor(totalSeconds || 0));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  let supportsDisplayTransition;
  function canTransitionDisplay() {
    if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
    if (!window.CSS || !CSS.supports("transition-behavior", "allow-discrete") || !document.body) {
      return false;
    }
    const probe = document.createElement("div");
    probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
    document.body.appendChild(probe);
    getComputedStyle(probe).display;
    probe.style.display = "none";
    supportsDisplayTransition = getComputedStyle(probe).display === "block";
    probe.remove();
    return supportsDisplayTransition;
  }

  function supportsTopLayerExit() {
    return Boolean(window.CSS && CSS.supports("overlay", "auto") && canTransitionDisplay());
  }

  async function closeDialogSmoothly(dialog) {
    if (!dialog || !dialog.open) return;
    if (!supportsTopLayerExit()) {
      dialog.setAttribute("data-closing", "");
      const animations = typeof dialog.getAnimations === "function" ? dialog.getAnimations({ subtree: true }) : [];
      if (animations.length > 0) {
        await Promise.race([
          Promise.allSettled(animations.map((a) => a.finished)),
          new Promise((r) => setTimeout(r, 350)),
        ]);
      }
      if (!dialog.hasAttribute("data-closing")) return;
      dialog.removeAttribute("data-closing");
    }
    dialog.close();
  }

  function installDialogFallbacks(dialog) {
    if (!dialog) return;
    // Fallback for browsers without native `closedby="any"` light-dismiss
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      dialog.addEventListener("click", (event) => {
        if (event.target !== dialog) return;
        const rect = dialog.getBoundingClientRect();
        const inside =
          rect.top <= event.clientY &&
          event.clientY <= rect.top + rect.height &&
          rect.left <= event.clientX &&
          event.clientX <= rect.left + rect.width;
        if (!inside) {
          closeDialogSmoothly(dialog);
        }
      });
    }
    dialog.addEventListener("cancel", (event) => {
      if (!supportsTopLayerExit()) {
        event.preventDefault();
        closeDialogSmoothly(dialog);
      }
    });
  }

  function syncGrowableFallback() {
    if (growableWrap && !CSS.supports("field-sizing", "content")) {
      growableWrap.dataset.replicatedValue = promptInput.value;
    }
  }

  // -------------------------------------------------------------------------
  // Safe DOM-Based Markdown Renderer (Zero innerHTML)
  // -------------------------------------------------------------------------
  function appendInlineMarkdown(parent, text) {
    const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\))/g;
    let lastIdx = 0;
    let match;

    while ((match = tokenRe.exec(text)) !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(text.slice(lastIdx, match.index)));
      }
      const token = match[0];
      if (token.startsWith("`")) {
        parent.appendChild(el("code", "inline-code", token.slice(1, -1)));
      } else if (token.startsWith("**")) {
        parent.appendChild(el("strong", "", token.slice(2, -2)));
      } else if (token.startsWith("*")) {
        parent.appendChild(el("em", "", token.slice(1, -1)));
      } else if (token.startsWith("[")) {
        const a = el("a", "", match[2]);
        a.href = match[3];
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        parent.appendChild(a);
      }
      lastIdx = tokenRe.lastIndex;
    }

    if (lastIdx < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIdx)));
    }
  }

  function buildCodeBlockElement(lang, codeText) {
    const wrap = el("div", "md-code-block");
    const header = el("div", "md-code-header");
    header.appendChild(el("span", "md-code-lang", lang || "code"));

    const copyBtn = el("button", "md-copy-btn", "Copy");
    copyBtn.type = "button";
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(codeText);
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1600);
      } catch {
        copyBtn.textContent = "Copy failed";
      }
    });
    header.appendChild(copyBtn);

    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.textContent = codeText;
    pre.appendChild(code);

    wrap.append(header, pre);
    return wrap;
  }

  function renderMarkdownInto(container, markdownText) {
    container.replaceChildren();
    const src = String(markdownText || "").replace(/\r\n/g, "\n");
    if (!src.trim()) return;

    const lines = src.split("\n");
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      // Fenced code blocks ```lang ... ```
      const fenceMatch = line.match(/^```([A-Za-z0-9_+-]*)\s*$/);
      if (fenceMatch) {
        const lang = fenceMatch[1] || "";
        const codeLines = [];
        i += 1;
        while (i < lines.length && !lines[i].match(/^```\s*$/)) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        container.appendChild(buildCodeBlockElement(lang, codeLines.join("\n")));
        continue;
      }

      if (!line.trim()) {
        i += 1;
        continue;
      }

      // Headings (# through ####)
      const hMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        const level = Math.min(4, hMatch[1].length);
        const heading = document.createElement(`h${level}`);
        appendInlineMarkdown(heading, hMatch[2].trim());
        container.appendChild(heading);
        i += 1;
        continue;
      }

      // Blockquote
      if (line.startsWith("> ")) {
        const bq = document.createElement("blockquote");
        const quoteLines = [];
        while (i < lines.length && lines[i].startsWith("> ")) {
          quoteLines.push(lines[i].slice(2));
          i += 1;
        }
        appendInlineMarkdown(bq, quoteLines.join("\n"));
        container.appendChild(bq);
        continue;
      }

      // Unordered list
      if (/^\s*[-*]\s+/.test(line)) {
        const ul = document.createElement("ul");
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          const li = document.createElement("li");
          appendInlineMarkdown(li, lines[i].replace(/^\s*[-*]\s+/, ""));
          ul.appendChild(li);
          i += 1;
        }
        container.appendChild(ul);
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        const ol = document.createElement("ol");
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          const li = document.createElement("li");
          appendInlineMarkdown(li, lines[i].replace(/^\s*\d+\.\s+/, ""));
          ol.appendChild(li);
          i += 1;
        }
        container.appendChild(ol);
        continue;
      }

      // Paragraph
      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].match(/^```/) &&
        !lines[i].match(/^#{1,4}\s+/) &&
        !lines[i].startsWith("> ") &&
        !/^\s*[-*]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i])
      ) {
        paraLines.push(lines[i]);
        i += 1;
      }
      const p = document.createElement("p");
      paraLines.forEach((pLine, idx) => {
        if (idx > 0) p.appendChild(document.createElement("br"));
        appendInlineMarkdown(p, pLine);
      });
      container.appendChild(p);
    }
  }

  // -------------------------------------------------------------------------
  // Thread History Rendering
  // -------------------------------------------------------------------------
  function currentThread() {
    return state.threads.find((t) => t.id === state.currentThreadId) || null;
  }

  async function ensureCurrentThread(firstPrompt) {
    let th = currentThread();
    if (!th) {
      th = {
        id: `th_${Date.now()}_${Math.random().toString(16).slice(2, 7)}`,
        title: (firstPrompt || "New Studio Session").slice(0, 44),
        updatedAt: Date.now(),
        messages: [],
      };
      state.threads.unshift(th);
      state.currentThreadId = th.id;
      await dbSaveThread(th);
      renderThreadList();
    }
    return th;
  }

  function renderThreadList() {
    threadList.replaceChildren();
    for (const th of state.threads) {
      const btn = el("button", `thread-item${th.id === state.currentThreadId ? " active" : ""}`, th.title || "Untitled");
      btn.type = "button";
      btn.addEventListener("click", () => selectThread(th.id));
      threadList.appendChild(btn);
    }
  }

  function selectThread(threadId) {
    state.currentThreadId = threadId;
    renderThreadList();
    renderChatFeed();
  }

  function renderChatFeed() {
    const th = currentThread();
    chatFeed.replaceChildren();
    if (!th || !th.messages.length) {
      chatFeed.appendChild(welcomeHero);
      welcomeHero.hidden = false;
      return;
    }
    welcomeHero.hidden = true;
    for (const m of th.messages) {
      chatFeed.appendChild(buildMessageElement(m));
    }
    chatFeed.scrollTop = chatFeed.scrollHeight;
  }

  function buildMessageElement(msg) {
    const wrap = el("article", `msg ${msg.role}`);
    if (msg.role === "user") {
      wrap.appendChild(el("div", "msg-text", msg.text || ""));
      if (msg.attachments && msg.attachments.length) {
        const strip = el("div", "attachment-strip");
        for (const a of msg.attachments) {
          strip.appendChild(el("span", "att-chip", a.name || a.mime || "attachment"));
        }
        wrap.appendChild(strip);
      }
      return wrap;
    }

    if (msg.thinking) {
      const det = document.createElement("details");
      det.className = "thinking-details";
      det.appendChild(el("summary", "", "Show thinking"));
      det.appendChild(el("div", "msg-text", msg.thinking));
      wrap.appendChild(det);
    }

    if (msg.text) {
      const md = el("div", "msg-markdown");
      renderMarkdownInto(md, msg.text);
      wrap.appendChild(md);
    }

    if (msg.stopped) {
      wrap.appendChild(el("div", "stopped-note", "Generation stopped."));
    }

    if (msg.media) {
      wrap.appendChild(buildMediaCard(msg.media, msg.sourcePrompt || ""));
    }

    if (msg.error) {
      wrap.appendChild(buildErrorCard(msg.error, msg.sourcePrompt || "", msg.params || {}));
    }
    return wrap;
  }

  function buildMediaCard(media, sourcePrompt) {
    const card = el("div", "media-card");
    const dataUrl = `data:${media.mime || "image/png"};base64,${media.data_b64 || ""}`;
    if ((media.kind || "").startsWith("video") || (media.mime || "").startsWith("video/")) {
      const vid = document.createElement("video");
      vid.src = dataUrl;
      vid.controls = true;
      vid.playsInline = true;
      card.appendChild(vid);
    } else {
      const img = document.createElement("img");
      img.src = dataUrl;
      img.alt = sourcePrompt || "Generated output";
      card.appendChild(img);
    }

    const actions = el("div", "media-actions");
    const addChip = (label, handler, cls = "btn-chip") => {
      const b = el("button", cls, label);
      b.type = "button";
      b.addEventListener("click", handler);
      actions.appendChild(b);
    };

    if (media.kind !== "video") {
      addChip("Edit", () => {
        attachDataUrl(media.filename || "edit_ref.png", media.mime || "image/png", dataUrl);
        $("modeSelect").value = "Image";
        promptInput.focus();
      });
      addChip("Animate", () => {
        attachDataUrl(media.filename || "animate_start.png", media.mime || "image/png", dataUrl);
        $("modeSelect").value = "Video";
        promptInput.value = "Animate this image with smooth cinematic camera movement";
        syncGrowableFallback();
        promptInput.focus();
      });
      addChip("Use as Character Ref", () => {
        attachDataUrl(media.filename || "character_ref.png", media.mime || "image/png", dataUrl);
        $("modeSelect").value = "Video";
        promptInput.value = "Replace the subject in my video with this reference character";
        syncGrowableFallback();
        promptInput.focus();
      });
    }

    addChip("Redo in Max", () => {
      setQuality("Max");
      promptInput.value = sourcePrompt;
      syncGrowableFallback();
      sendMessage();
    });

    addChip("Download", () => {
      const a = document.createElement("a");
      a.href = dataUrl;
      a.download = media.filename || (media.kind === "video" ? "omni_output.mp4" : "omni_output.png");
      a.click();
    });

    addChip("Diagnose / Fix", () => {
      openDiagnoseModal({
        userPrompt: sourcePrompt,
        parameters: media.params || { workflow: media.workflow },
        mediaB64: media.data_b64,
        mediaKind: media.kind || "image",
        errorMessage: null,
      });
    });

    card.appendChild(actions);
    if (media.final_prompt && media.final_prompt !== media.original_prompt) {
      const det = document.createElement("details");
      det.className = "thinking-details pe-details";
      det.appendChild(el("summary", "", media.workflow === "noctq_edit" ? "Show refined instruction" : "Show refined prompt"));
      det.appendChild(el("div", "msg-text thinking-body", media.final_prompt));
      card.appendChild(det);
    } else if (media.pe_note && media.pe_note !== "refined") {
      card.appendChild(el("div", "stopped-note", `Prompt enhancer: ${media.pe_note}`));
    }
    return card;
  }

  function buildErrorCard(errorText, sourcePrompt, params) {
    const card = el("div", "error-card");
    card.appendChild(el("strong", "", "Turn Error"));
    card.appendChild(el("div", "msg-text", errorText));
    const actions = el("div", "media-actions");
    const diagBtn = el("button", "btn-chip", "Diagnose / Fix");
    diagBtn.type = "button";
    diagBtn.addEventListener("click", () => {
      openDiagnoseModal({
        userPrompt: sourcePrompt,
        parameters: params,
        mediaB64: null,
        mediaKind: "error",
        errorMessage: errorText,
      });
    });
    actions.appendChild(diagBtn);
    card.appendChild(actions);
    return card;
  }

  function buildApprovalCard(evt) {
    const isTier2 = evt.tier === "tier_2";
    const card = el("div", `approval-card${isTier2 ? " tier-2" : ""}`);

    const top = el("div", "approval-top");
    top.appendChild(el("strong", "", `Approval Required: ${evt.tool}`));

    const badges = el("div", "approval-actions");
    const tierBadge = el("span", `badge${isTier2 ? " badge-tier2" : ""}`, isTier2 ? "Tier 2 · Always Confirm" : "Tier 1 · Confirm First");
    const targetText =
      evt.execution_target === "local_host"
        ? "Local PC Only"
        : evt.execution_target === "colab_no_net"
          ? "Colab (No Internet)"
          : "Colab GPU";
    const targetBadge = el(
      "span",
      `badge ${evt.execution_target === "local_host" ? "badge-local" : "badge-nonet"}`,
      targetText
    );
    badges.append(tierBadge, targetBadge);
    top.appendChild(badges);
    card.appendChild(top);

    if (evt.description) {
      card.appendChild(el("div", "muted-small", evt.description));
    }

    card.appendChild(el("pre", "code-preview", JSON.stringify(evt.args || {}, null, 2)));

    const actions = el("div", "approval-actions");
    const resolveCall = async (decision, label) => {
      actions.replaceChildren(el("span", "muted-small", `Decision sent: ${label}`));
      await fetch(`/api/approve/${encodeURIComponent(evt.call_id)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision }),
      });
      refreshTelemetry();
    };

    const btnOnce = el("button", "btn-primary", "Approve once");
    btnOnce.type = "button";
    btnOnce.addEventListener("click", () => resolveCall("approve_once", "Approved once"));
    actions.appendChild(btnOnce);

    if (evt.can_always_allow && !isTier2) {
      const btnAlways = el("button", "btn-chip", "Always allow (session)");
      btnAlways.type = "button";
      btnAlways.addEventListener("click", () => resolveCall("always_allow_session", "Always allowed (session)"));
      actions.appendChild(btnAlways);
    }

    const btnCancel = el("button", "btn-stop-gpu", "Cancel");
    btnCancel.type = "button";
    btnCancel.addEventListener("click", () => resolveCall("cancel", "Cancelled"));
    actions.appendChild(btnCancel);

    card.appendChild(actions);
    return card;
  }

  // -------------------------------------------------------------------------
  // Attachments (File Picker, Drag-and-Drop, Clipboard Paste)
  // -------------------------------------------------------------------------
  function attachDataUrl(name, mime, dataUrl) {
    state.attachments.push({ name, mime, data_b64: dataUrl });
    renderAttachments();
  }

  function handleFiles(fileList) {
    for (const file of Array.from(fileList || [])) {
      const reader = new FileReader();
      reader.onload = () => {
        attachDataUrl(file.name, file.type || "application/octet-stream", String(reader.result || ""));
      };
      reader.readAsDataURL(file);
    }
  }

  function renderAttachments() {
    attachmentStrip.replaceChildren();
    attachmentStrip.hidden = state.attachments.length === 0;
    state.attachments.forEach((att, idx) => {
      const chip = el("div", "att-chip");
      if (att.mime.startsWith("image/")) {
        const img = document.createElement("img");
        img.src = att.data_b64;
        img.alt = att.name;
        chip.appendChild(img);
      }
      chip.appendChild(el("span", "", att.name.slice(0, 24)));
      const rm = el("button", "btn-link", "✕");
      rm.type = "button";
      rm.setAttribute("aria-label", `Remove ${att.name}`);
      rm.addEventListener("click", () => {
        state.attachments.splice(idx, 1);
        renderAttachments();
      });
      chip.appendChild(rm);
      attachmentStrip.appendChild(chip);
    });
  }

  // -------------------------------------------------------------------------
  // Morphing Send / Stop Button & SSE Chat Execution
  // -------------------------------------------------------------------------
  function setStreamingUi(active) {
    state.isStreaming = active;
    sendBtn.classList.toggle("is-streaming", active);
    sendBtn.type = active ? "button" : "submit";
    sendBtn.setAttribute("aria-label", active ? "Stop generation" : "Send message");
    sendBtn.title = active ? "Stop generation" : "Send message";
  }

  async function stopActiveGeneration() {
    if (!state.isStreaming) return;
    state.cancelRequested = true;
    const turnId = state.activeTurnId;
    if (state.activeAbortController) {
      state.activeAbortController.abort();
    }
    if (turnId) {
      fetch(`/api/chat/cancel/${encodeURIComponent(turnId)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      }).catch(() => {});
    }
  }

  // -------------------------------------------------------------------------
  // Conversation memory: what the Brain gets to see of earlier turns
  // -------------------------------------------------------------------------
  const HISTORY_MAX_MESSAGES = 24;
  const HISTORY_NOTE_CHARS = 900;

  // Text-only replay of the open chat (media blobs never leave the browser here; the
  // Brain only gets short notes such as the final prompt of a generated image).
  function buildHistoryForServer(messages) {
    const out = [];
    for (const m of messages) {
      if (m.role === "user") {
        const bits = [];
        if (m.text) bits.push(m.text);
        const names = (m.attachments || []).filter((a) => (a.mime || "").startsWith("image/")).map((a) => a.name);
        if (names.length) bits.push(`[attached image: ${names.join(", ")}]`);
        if (bits.length) out.push({ role: "user", content: bits.join("\n") });
      } else if (m.role === "assistant") {
        const bits = [];
        if (m.text) bits.push(m.text);
        if (m.media) {
          const kind = m.media.kind === "video" ? "video" : "image";
          const verb = m.media.workflow === "noctq_edit" ? "Edited" : "Generated";
          const fp = (m.media.final_prompt || "").slice(0, HISTORY_NOTE_CHARS);
          bits.push(`[${verb} ${kind}${fp ? ` — final prompt: ${fp}` : ""}]`);
        }
        if (m.error) bits.push(`[That turn failed: ${String(m.error).slice(0, 200)}]`);
        if (bits.length) out.push({ role: "assistant", content: bits.join("\n") });
      }
    }
    return out.slice(-HISTORY_MAX_MESSAGES);
  }

  // Most recent image of this chat (generated or uploaded), so "make it darker" can edit it.
  function findContextImage(messages) {
    for (let i = messages.length - 1; i >= 0 && i >= messages.length - 8; i--) {
      const m = messages[i];
      if (m.role === "assistant" && m.media && m.media.kind !== "video" && m.media.data_b64) {
        return { mime: m.media.mime || "image/png", data_b64: m.media.data_b64 };
      }
      if (m.role === "user") {
        const a = (m.attachments || []).slice().reverse().find((x) => (x.mime || "").startsWith("image/") && x.data_b64);
        if (a) return { mime: a.mime, data_b64: a.data_b64 };
      }
    }
    return null;
  }

  function findLastFinalPrompt(messages) {
    for (let i = messages.length - 1; i >= 0; i--) {
      const m = messages[i];
      if (m.role === "assistant" && m.media && m.media.final_prompt) return m.media.final_prompt;
    }
    return "";
  }

  async function sendMessage() {
    const text = promptInput.value.trim();
    if ((!text && state.attachments.length === 0) || state.isStreaming) return;

    const th = await ensureCurrentThread(text || "Media Studio Turn");
    const sentAttachments = state.attachments.slice();
    // Snapshot memory BEFORE this turn's user message is appended
    const history = buildHistoryForServer(th.messages);
    const contextImage = sentAttachments.some((a) => (a.mime || "").startsWith("image/"))
      ? null
      : findContextImage(th.messages);
    const lastFinalPrompt = findLastFinalPrompt(th.messages);
    state.attachments = [];
    renderAttachments();
    promptInput.value = "";
    syncGrowableFallback();

    const userMsg = {
      role: "user",
      text,
      // data kept locally (IndexedDB only) so later turns can edit this upload
      attachments: sentAttachments.map((a) => ({ name: a.name, mime: a.mime, data_b64: a.data_b64 })),
    };
    th.messages.push(userMsg);
    th.updatedAt = Date.now();
    await dbSaveThread(th);
    renderChatFeed();

    const turnId = `turn_${Date.now()}_${Math.random().toString(16).slice(2, 8)}`;
    const controller = new AbortController();
    state.activeTurnId = turnId;
    state.activeAbortController = controller;
    state.cancelRequested = false;
    setStreamingUi(true);

    const liveWrap = el("article", "msg assistant");
    const stagePill = el("div", "stage-pill", $("modeSelect").value === "Chat" ? "Thinking..." : "Routing...");
    const thinkingSlot = el("div");
    const textNode = el("div", "msg-markdown");
    liveWrap.append(stagePill, thinkingSlot, textNode);
    chatFeed.appendChild(liveWrap);
    chatFeed.scrollTop = chatFeed.scrollHeight;

    // Live thinking panel: open while the model reasons, collapses to "Show thinking"
    // as soon as the first answer token arrives (Gemini-style).
    let thinkDet = null;
    let thinkSummary = null;
    let thinkBody = null;
    let answerStarted = false;
    let renderQueued = false;
    const ensureThinking = (live) => {
      if (!thinkDet) {
        thinkDet = document.createElement("details");
        thinkDet.className = "thinking-details";
        thinkSummary = el("summary", "", live ? "Thinking..." : "Show thinking");
        thinkBody = el("div", "msg-text thinking-body", "");
        thinkDet.append(thinkSummary, thinkBody);
        thinkingSlot.appendChild(thinkDet);
      }
      if (live && !answerStarted) {
        thinkDet.open = true;
        thinkDet.classList.add("is-live");
        thinkSummary.textContent = "Thinking...";
      }
    };
    const collapseThinking = () => {
      if (!thinkDet) return;
      thinkDet.classList.remove("is-live");
      thinkDet.open = false;
      thinkSummary.textContent = "Show thinking";
    };
    // Batch DOM work to one paint per frame while tokens stream in.
    const scheduleRender = () => {
      if (renderQueued) return;
      renderQueued = true;
      requestAnimationFrame(() => {
        renderQueued = false;
        if (thinkBody) {
          thinkBody.textContent = assistantRecord.thinking;
          if (thinkDet.open) thinkBody.scrollTop = thinkBody.scrollHeight;
        }
        renderMarkdownInto(textNode, assistantRecord.text);
        chatFeed.scrollTop = chatFeed.scrollHeight;
      });
    };

    const assistantRecord = {
      role: "assistant",
      text: "",
      thinking: "",
      media: null,
      error: null,
      stopped: false,
      sourcePrompt: text,
      params: {
        quality: state.quality,
        mode: $("modeSelect").value,
        style: $("styleSelect").value,
        image_pipeline: state.imagePipeline,
        audio: $("audioSelect").value,
        aspect: $("aspectSelect").value,
      },
    };

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          turn_id: turnId,
          message: text,
          quality: state.quality,
          mode: $("modeSelect").value,
          style: $("styleSelect").value,
          image_pipeline: state.imagePipeline,
          audio: $("audioSelect").value,
          aspect: $("aspectSelect").value,
          web_search: state.webSearch,
          active_loras: Array.from(state.activeLoras.values()),
          attachments: sentAttachments,
          history,
          context_image: contextImage,
          last_final_prompt: lastFinalPrompt,
          pe_refine: state.peRefine,
          pe_thinking: state.peThink,
        }),
      });

      if (!resp.ok) {
        const errObj = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
        throw new Error(errObj.error || errObj.detail || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";

        for (const chunk of parts) {
          const line = chunk.split("\n").find((l) => l.startsWith("data:"));
          if (!line) continue;
          const evt = JSON.parse(line.slice(5).trim());

          if (evt.type === "stage") {
            stagePill.textContent = evt.text || "Working...";
          } else if (evt.type === "thinking_delta") {
            assistantRecord.thinking += evt.text || "";
            ensureThinking(true);
            scheduleRender();
          } else if (evt.type === "thinking") {
            assistantRecord.thinking += (assistantRecord.thinking ? "\n" : "") + (evt.text || "");
            ensureThinking(false);
            scheduleRender();
          } else if (evt.type === "tool_approval_required") {
            stagePill.textContent = `Waiting for your approval (${evt.tool})...`;
            liveWrap.appendChild(buildApprovalCard(evt));
          } else if (evt.type === "host_tool_request") {
            stagePill.textContent = `Running ${evt.tool} strictly on your Local PC...`;
          } else if (evt.type === "token") {
            if (!answerStarted) {
              answerStarted = true;
              collapseThinking();
            }
            assistantRecord.text += evt.text || "";
            scheduleRender();
          } else if (evt.type === "media") {
            assistantRecord.media = evt;
            liveWrap.appendChild(buildMediaCard(evt, text));
          } else if (evt.type === "error") {
            assistantRecord.error = evt.error || "Unknown error";
            liveWrap.appendChild(buildErrorCard(assistantRecord.error, text, assistantRecord.params));
          } else if (evt.type === "done") {
            if (evt.cancelled) {
              assistantRecord.stopped = true;
              liveWrap.appendChild(el("div", "stopped-note", "Generation stopped."));
            }
            collapseThinking();
            stagePill.remove();
          }
          chatFeed.scrollTop = chatFeed.scrollHeight;
        }
      }
    } catch (err) {
      stagePill.remove();
      collapseThinking();
      if (state.cancelRequested || (err && err.name === "AbortError")) {
        assistantRecord.stopped = true;
        liveWrap.appendChild(el("div", "stopped-note", "Generation stopped."));
      } else {
        assistantRecord.error = String((err && err.message) || err);
        liveWrap.appendChild(buildErrorCard(assistantRecord.error, text, assistantRecord.params));
      }
    } finally {
      state.activeTurnId = null;
      state.activeAbortController = null;
      state.cancelRequested = false;
      setStreamingUi(false);
      th.messages.push(assistantRecord);
      th.updatedAt = Date.now();
      await dbSaveThread(th);
    }
  }

  // -------------------------------------------------------------------------
  // Dynamic Gemini-Style Model & Stack Selector (<select appearance: base-select>)
  // -------------------------------------------------------------------------
  function buildRichOption(value, title, badgeText, badgeClass, descText, disabled = false) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.disabled = Boolean(disabled);

    const main = el("span", "opt-main");
    const t = el("span", "opt-title", title);
    t.appendChild(el("span", "visually-hidden", " — "));
    main.appendChild(t);

    if (badgeText) {
      const b = el("span", `opt-badge${badgeClass ? " " + badgeClass : ""}`, badgeText);
      b.appendChild(el("span", "visually-hidden", ". "));
      main.appendChild(b);
    }
    opt.appendChild(main);

    if (descText) {
      opt.appendChild(el("span", "opt-desc", descText));
    }
    return opt;
  }

  function renderModelSelector() {
    const models = state.modelsConfig || {};
    const remote = state.lastRemoteStatus || {};
    const activeBrain = remote.active_brain || {};
    const brainId = activeBrain.id || "brain_gemma4_heretic";
    const brainReady = Boolean(remote.brain_ready);
    const brainWarming = Boolean(remote.brain_boot && remote.brain_boot.warming && !brainReady);
    const quantTag = activeBrain.quant_tag || (remote.vram && remote.vram.quant_tier === "max" ? "Q8_0" : "i1-IQ4_XS");
    const imgReady = Boolean(remote.image_ready || (remote.image_boot && remote.image_boot.image_ready));
    const imgPct = Number((remote.image_boot && remote.image_boot.progress_pct) || 0);
    const pf = remote.prefetch || {};
    const videoStatus = pf.completed ? "Ready" : pf.active ? `Fetching ${pf.progress_pct || 0}%` : "Lazy";

    const sig = JSON.stringify([
      brainId,
      quantTag,
      brainReady,
      brainWarming,
      imgReady,
      imgPct,
      videoStatus,
      state.imagePipeline,
      Object.keys(models),
    ]);
    if (sig === state.lastModelSelectSig) return;
    state.lastModelSelectSig = sig;

    const brainCfg = models[brainId] || {};
    const shortBrainName = (brainCfg.display_name || "Gemma 4 31B Heretic").split("(")[0].trim();
    const brainBadge = brainReady ? `${quantTag} · Loaded` : brainWarming ? `${quantTag} · Warming` : `${quantTag} · Booting`;
    const brainBadgeCls = brainReady ? "opt-badge-live" : "opt-badge-warn";

    modelSelect.replaceChildren();

    // Native <button><selectedcontent></selectedcontent></button> for base-select trigger mirroring
    const btn = document.createElement("button");
    btn.type = "button";
    btn.appendChild(document.createElement("selectedcontent"));
    modelSelect.appendChild(btn);

    const grpPipelines = document.createElement("optgroup");
    grpPipelines.label = "Active Brain + Image Pipeline";

    const noctStatus = imgReady ? "Ready" : imgPct > 0 ? `Loading ${imgPct}%` : "Loading";
    const optNoct = buildRichOption(
      "image_noctq_v4",
      `${shortBrainName}`,
      brainBadge,
      brainBadgeCls,
      `Image: Noct-Q V4 (${noctStatus}) · Video: Wan 2.2 (${videoStatus}) · MMAudio (${videoStatus})`
    );
    optNoct.selected = state.imagePipeline === "image_noctq_v4";
    grpPipelines.appendChild(optNoct);

    const animeCfg = models.image_anime_sdxl || {};
    const optAnime = buildRichOption(
      "image_anime_sdxl",
      `${shortBrainName} · Anime SDXL`,
      "Lazy",
      "",
      `Image: ${animeCfg.display_name || "Uncensored Illustrious/Pony SDXL"} (downloads on first use)`
    );
    optAnime.selected = state.imagePipeline === "image_anime_sdxl";
    grpPipelines.appendChild(optAnime);

    modelSelect.appendChild(grpPipelines);

    // Show registered alternate Brains & Multimodal Stack readiness for at-a-glance visibility
    const grpStack = document.createElement("optgroup");
    grpStack.label = "Registered Brains & Multimodal Stack";

    for (const [mid, entry] of Object.entries(models)) {
      if (!mid.startsWith("brain_") || mid === brainId) continue;
      const cleanName = (entry.display_name || mid).split("(")[0].trim();
      grpStack.appendChild(
        buildRichOption(
          `info_${mid}`,
          cleanName,
          "Lazy",
          "",
          `Launch with: .\\omni.ps1 start --brain ${mid}`,
          true
        )
      );
    }

    grpStack.appendChild(
      buildRichOption(
        "info_video_wan22",
        "Wan 2.2 14B Video + Animate",
        videoStatus,
        pf.completed ? "opt-badge-live" : pf.active ? "opt-badge-warn" : "",
        "I2V, T2V, Restyle & Zero-Click Character Replacement",
        true
      )
    );
    grpStack.appendChild(
      buildRichOption(
        "info_audio_mmaudio",
        "MMAudio Large 44k v2",
        videoStatus,
        pf.completed ? "opt-badge-live" : pf.active ? "opt-badge-warn" : "",
        "Synced Video Audio Synthesizer (lazy custom node)",
        true
      )
    );
    modelSelect.appendChild(grpStack);
  }

  // -------------------------------------------------------------------------
  // Diagnose / Fix Advisor Modal
  // -------------------------------------------------------------------------
  async function openDiagnoseModal({ userPrompt, parameters, mediaB64, mediaKind, errorMessage }) {
    const body = $("diagnoseBody");
    const saveBtn = $("saveTestedLoraBtn");
    saveBtn.hidden = true;
    state.lastDiagnoseBrief = "";
    state.lastInstalledLoraEntry = null;
    body.replaceChildren(el("div", "loading-row", "Running Gemma 4 31B Vision inspection (full Thinking)..."));
    diagnoseDialog.showModal();

    try {
      const resp = await fetch("/api/diagnose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_prompt: userPrompt,
          parameters,
          media_b64: mediaB64,
          media_kind: mediaKind,
          error_message: errorMessage,
        }),
      });
      const report = await resp.json();
      state.lastDiagnoseBrief = report.upgrade_brief_markdown || "";
      renderDiagnoseReport(report, userPrompt);
    } catch (err) {
      body.replaceChildren(el("div", "error-card", `Diagnosis request failed: ${err.message || err}`));
    }
  }

  function renderDiagnoseReport(report, userPrompt) {
    const body = $("diagnoseBody");
    body.replaceChildren();

    const summary = el("div", "approval-card");
    summary.appendChild(el("strong", "", `Root Cause (${report.category || "analysis"} · ${report.severity || "medium"})`));
    summary.appendChild(el("div", "msg-text", report.root_cause || "No root cause returned."));
    body.appendChild(summary);

    if (report.immediate_fixes && report.immediate_fixes.length) {
      body.appendChild(el("strong", "", "Immediate Fix Options"));
      for (const fix of report.immediate_fixes) {
        const row = el("div", "fix-card");
        const info = el("div");
        info.appendChild(el("strong", "", fix.label || fix.id));
        info.appendChild(el("div", "muted-small", fix.description || ""));
        const applyBtn = el(
          "button",
          fix.tier === "tier_2" ? "btn-stop-gpu" : "btn-primary",
          fix.tier === "tier_2" ? "Approve & Apply (Tier 2)" : "Apply Fix"
        );
        applyBtn.type = "button";
        applyBtn.addEventListener("click", () => applyDiagnoseFix(fix, userPrompt, applyBtn));
        row.append(info, applyBtn);
        body.appendChild(row);
      }
    }

    body.appendChild(el("strong", "", "Upgrade Brief for Antigravity"));
    body.appendChild(el("pre", "code-preview", report.upgrade_brief_markdown || ""));
  }

  async function applyDiagnoseFix(fix, userPrompt, btn) {
    btn.disabled = true;
    btn.textContent = "Applying...";
    try {
      const resp = await fetch("/api/diagnose/apply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fix, tier2_confirmed: true }),
      });
      const data = await resp.json();
      if (data.suggested_config_entry) {
        state.lastInstalledLoraEntry = data.suggested_config_entry;
        $("saveTestedLoraBtn").hidden = false;
        btn.textContent = "Installed (Session)";
      } else {
        btn.textContent = "Applied";
        if (fix.params && fix.params.preset) setQuality(fix.params.preset);
        if (fix.params && fix.params.style) $("styleSelect").value = fix.params.style;
        await closeDialogSmoothly(diagnoseDialog);
        if (userPrompt) {
          promptInput.value = userPrompt;
          syncGrowableFallback();
          sendMessage();
        }
      }
    } catch {
      btn.textContent = "Failed";
      btn.disabled = false;
    }
  }

  // -------------------------------------------------------------------------
  // Config, LoRAs & Live CU / GPU Telemetry Polling
  // -------------------------------------------------------------------------
  function setQuality(q) {
    state.quality = q;
    document.querySelectorAll("#qualityGroup .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.quality === q);
    });
  }

  async function loadHostConfig() {
    try {
      const resp = await fetch("/api/host/config");
      if (!resp.ok) return;
      const cfg = await resp.json();
      state.modelsConfig = cfg.models || {};
      state.availableLoras = cfg.loras || [];
      state.webSearch = Boolean(cfg.web_search_enabled);
      updateWebSearchButton();
      renderLoraPicker();
      renderModelSelector();
    } catch {
      // Offline preview mode
    }
  }

  function renderLoraPicker() {
    const box = $("loraListContainer");
    box.replaceChildren();
    for (const lora of state.availableLoras) {
      const row = el("div", "lora-row");
      const left = el("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.activeLoras.has(lora.id);
      cb.addEventListener("change", () => {
        if (cb.checked) {
          state.activeLoras.set(lora.id, { ...lora, strength: lora.default_strength ?? 0.8 });
        } else {
          state.activeLoras.delete(lora.id);
        }
        $("activeLoraCount").textContent = String(state.activeLoras.size);
      });
      left.append(cb, document.createTextNode(` ${lora.name}`));
      const right = el("span", "muted-small", `${lora.default_strength ?? 0.8}`);
      row.append(left, right);
      box.appendChild(row);
    }
  }

  function updatePeButtons() {
    const r = $("peRefineToggle");
    const t = $("peThinkToggle");
    r.setAttribute("aria-pressed", String(state.peRefine));
    r.textContent = state.peRefine ? "Refine: On" : "Refine: Off";
    t.setAttribute("aria-pressed", String(state.peThink));
    t.textContent = state.peThink ? "Think: On" : "Think: Off";
    t.disabled = !state.peRefine;
  }

  function updateWebSearchButton() {
    const btn = $("webSearchToggle");
    btn.setAttribute("aria-pressed", String(state.webSearch));
    btn.textContent = state.webSearch ? "Web: On" : "Web: Off";
    $("auditWebSearch").textContent = state.webSearch ? "On (Local PC Only)" : "Off (Local PC Only)";
  }

  function updateStackChip(id, label, stateClass) {
    const node = $(id);
    if (!node) return;
    node.textContent = label;
    node.classList.remove("is-ready", "is-loading");
    if (stateClass) node.classList.add(stateClass);
  }

  async function refreshTelemetry() {
    try {
      const resp = await fetch("/api/host/telemetry");
      if (!resp.ok) return;
      const data = await resp.json();
      const host = data.host || {};
      const remote = data.remote || {};
      const idle = data.idle || {};
      state.lastRemoteStatus = remote;

      const cuRate = Number(host.cu_rate_usd || 0.0999);
      const burnCu = Number(host.session_cu_used || 0);
      const burnUsd = Number(host.session_usd_used || 0);
      const rateHr = Number(host.burn_rate_cu_hr || 0);
      const usdHr = Number(host.burn_rate_usd_hr || rateHr * cuRate);

      // Available CU Balance & Dollar Value
      if (host.balance_cu !== null && host.balance_cu !== undefined) {
        const balCu = Number(host.balance_cu);
        const balUsd = host.balance_usd !== null && host.balance_usd !== undefined ? Number(host.balance_usd) : balCu * cuRate;
        const balLabel = `${balCu.toFixed(2)} CU · $${balUsd.toFixed(2)} left`;
        $("cuBalanceText").textContent = balLabel;
        $("popBalanceVal").textContent = `${balCu.toFixed(2)} CU · $${balUsd.toFixed(2)}`;
      } else {
        $("cuBalanceText").textContent = `${host.gpu_tier || "L4"} · ${rateHr.toFixed(2)} CU/hr`;
        $("popBalanceVal").textContent = "Polling Colab...";
      }

      $("cuBurnText").textContent = `-${burnCu.toFixed(3)} CU`;
      $("popSessionBurnVal").textContent = `${burnCu.toFixed(3)} CU · $${burnUsd.toFixed(3)}`;
      $("sessionRateSub").textContent = `${host.gpu_tier || "L4"} · ${rateHr.toFixed(2)} CU/hr (~$${usdHr.toFixed(2)}/hr)`;
      $("gpuTierLabel").textContent = host.gpu_tier || "L4";

      const connected = Boolean(remote.connected);
      $("connDot").classList.toggle("connected", connected);

      if (remote.vram) {
        const total = Number(remote.vram.total_vram_gb || 24);
        const used = Number(remote.vram.used_vram_gb || 0);
        const pct = Math.min(100, Math.round((used / Math.max(1, total)) * 100));
        $("vramBarFill").style.width = `${pct}%`;
        $("vramText").textContent = `${used.toFixed(1)} / ${total.toFixed(0)} GB`;
        const warmingBrain = Boolean(remote.brain_boot && remote.brain_boot.warming && !remote.brain_ready);
        $("engineBadge").textContent = warmingBrain ? "WARMING" : (remote.vram.active_engine || "IDLE");
      }

      // Header Image Readiness Pill
      const imgDot = $("imageStatusDot");
      const imgText = $("imageStatusText");
      const imgBar = $("imageProgressBar");
      const imgFill = $("imageProgressFill");
      const imgPill = $("imageStatusPill");
      const ib = remote.image_boot || {};
      const imgReady = Boolean(remote.image_ready || ib.image_ready);
      if (imgDot && imgText && imgBar && imgFill && imgPill) {
        imgDot.classList.remove("ready", "loading", "error");
        if (!connected) {
          imgText.textContent = "Offline";
          imgBar.hidden = true;
          imgPill.title = "Waiting for Colab SSH tunnel";
        } else if (imgReady) {
          imgDot.classList.add("ready");
          imgText.textContent = "Noct-Q Ready";
          imgBar.hidden = true;
          imgPill.title = "Noct-Q V4 & ComfyUI ready for instant image generation";
        } else if (ib.error) {
          imgDot.classList.add("error");
          imgText.textContent = "Image Error";
          imgBar.hidden = true;
          imgPill.title = `Background image boot error: ${ib.error}`;
        } else {
          const pct = Math.max(0, Math.min(100, Number(ib.progress_pct || 0)));
          imgDot.classList.add("loading");
          imgText.textContent = pct > 0 ? `Noct-Q ${pct}%` : "Noct-Q loading...";
          imgBar.hidden = false;
          imgFill.style.width = `${pct}%`;
          imgPill.title = ib.stage || "Downloading Noct-Q V4 & launching ComfyUI in background";
        }
      }

      // Popover Multimodal Stack Readiness Chips
      const brainReady = Boolean(remote.brain_ready);
      const ab = remote.active_brain || {};
      updateStackChip(
        "stackBrainChip",
        `Brain (${ab.quant_tag || "L4"}): ${brainReady ? "Loaded" : "Warming"}`,
        brainReady ? "is-ready" : "is-loading"
      );
      updateStackChip(
        "stackImageChip",
        `Noct-Q V4: ${imgReady ? "Ready" : ib.progress_pct ? ib.progress_pct + "%" : "Loading"}`,
        imgReady ? "is-ready" : "is-loading"
      );

      if (remote.prefetch) {
        const pf = remote.prefetch;
        $("prefetchBar").hidden = !pf.active && !pf.completed;
        $("prefetchFill").style.width = `${pf.progress_pct || 0}%`;
        $("prefetchBtn").textContent = pf.completed
          ? "Video & Audio Ready"
          : pf.active
            ? `Fetching ${pf.progress_pct || 0}%`
            : "Pre-Fetch Video";
        const vidLabel = pf.completed ? "Ready" : pf.active ? `${pf.progress_pct || 0}%` : "Lazy";
        const vidCls = pf.completed ? "is-ready" : pf.active ? "is-loading" : "";
        updateStackChip("stackVideoChip", `Wan 2.2: ${vidLabel}`, vidCls);
        updateStackChip("stackAudioChip", `MMAudio: ${vidLabel}`, vidCls);
      }

      if (remote.privacy) {
        $("auditDrive").textContent = remote.privacy.drive_mounted ? "MOUNTED (Vault)" : "Off (Zero-Persistence)";
        $("auditHfCache").textContent = remote.privacy.hf_cache_exists ? "Active" : "Clean / Wiped";
      }

      if (remote.permissions) {
        const list = remote.permissions.always_allowed_tier1 || [];
        const box = $("alwaysAllowList");
        box.replaceChildren();
        if (!list.length) {
          box.appendChild(el("div", "muted-small", "No Tier-1 tools auto-approved yet. Tier-2 actions always confirm."));
        } else {
          for (const tool of list) {
            const r = el("div", "lora-row");
            r.appendChild(el("span", "", tool));
            const rev = el("button", "btn-link", "Revoke");
            rev.type = "button";
            rev.addEventListener("click", async () => {
              await fetch("/api/permissions/reset", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ tool }),
              });
              refreshTelemetry();
            });
            r.appendChild(rev);
            box.appendChild(r);
          }
        }
      }

      renderModelSelector();

      // 5-Minute Idle Shutdown Countdown Warning Modal
      if (idle.warning_active) {
        $("idleCountdownText").textContent = formatMMSS(idle.seconds_remaining);
        if (!idleWarningDialog.open) {
          idleWarningDialog.showModal();
          state.idleWarningShown = true;
        }
      } else if (idleWarningDialog.open && state.idleWarningShown) {
        closeDialogSmoothly(idleWarningDialog);
        state.idleWarningShown = false;
      }
    } catch {
      $("connDot").classList.remove("connected");
    }
  }

  // -------------------------------------------------------------------------
  // Sidebar Toggle & Event Wiring
  // -------------------------------------------------------------------------
  function setSidebarCollapsed(collapsed) {
    studioShell.classList.toggle("sidebar-collapsed", collapsed);
    $("sidebarCollapseBtn").setAttribute("aria-expanded", String(!collapsed));
    $("sidebarExpandBtn").setAttribute("aria-expanded", String(!collapsed));
    try {
      localStorage.setItem("omni_sidebar_collapsed", collapsed ? "1" : "0");
    } catch {
      // Ignore storage errors
    }
  }

  function triggerStopGpu() {
    if (!confirm("Wipe remote RAM/cache and cleanly shut down your Colab GPU now?")) return;
    fetch("/api/host/stop", { method: "POST" }).catch(() => {});
  }

  function wireEvents() {
    $("sidebarCollapseBtn").addEventListener("click", () => setSidebarCollapsed(true));
    $("sidebarExpandBtn").addEventListener("click", () => setSidebarCollapsed(false));

    modelSelect.addEventListener("change", () => {
      const val = modelSelect.value;
      if (val === "image_noctq_v4" || val === "image_anime_sdxl") {
        state.imagePipeline = val;
        if (val === "image_anime_sdxl") {
          $("styleSelect").value = "Anime";
        } else if ($("styleSelect").value === "Anime") {
          $("styleSelect").value = "Auto";
        }
      }
    });

    $("newChatBtn").addEventListener("click", () => {
      state.currentThreadId = null;
      renderThreadList();
      renderChatFeed();
      promptInput.focus();
    });

    $("wipeAllHistoryBtn").addEventListener("click", async () => {
      if (!confirm("Permanently delete all local chat history and media blobs from this browser?")) return;
      await dbClearAllThreads();
      state.threads = [];
      state.currentThreadId = null;
      renderThreadList();
      renderChatFeed();
    });

    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        promptInput.value = card.dataset.prompt || "";
        syncGrowableFallback();
        promptInput.focus();
      });
    });

    document.querySelectorAll("#qualityGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setQuality(btn.dataset.quality));
    });

    $("webSearchToggle").addEventListener("click", async () => {
      state.webSearch = !state.webSearch;
      updateWebSearchButton();
      await fetch("/api/host/web-search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: state.webSearch }),
      }).catch(() => {});
    });

    // Prompt-enhancer toggles (Refine prompt / Thinking)
    updatePeButtons();
    $("peRefineToggle").addEventListener("click", () => {
      state.peRefine = !state.peRefine;
      localStorage.setItem("omni.peRefine", state.peRefine ? "1" : "0");
      updatePeButtons();
    });
    $("peThinkToggle").addEventListener("click", () => {
      state.peThink = !state.peThink;
      localStorage.setItem("omni.peThink", state.peThink ? "1" : "0");
      updatePeButtons();
    });

    $("idleSelect").addEventListener("change", async (e) => {
      const minutes = Number(e.target.value);
      await fetch("/api/host/idle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ idle_minutes: minutes }),
      }).catch(() => {});
    });

    $("prefetchBtn").addEventListener("click", async () => {
      await fetch("/api/prefetch/video", { method: "POST" }).catch(() => {});
      refreshTelemetry();
    });

    $("wipeSessionBtn").addEventListener("click", async () => {
      await fetch("/api/wipe", { method: "POST" }).catch(() => {});
      refreshTelemetry();
    });

    $("stopGpuBtn").addEventListener("click", triggerStopGpu);
    $("popoverStopGpuBtn").addEventListener("click", triggerStopGpu);

    $("resetPermsBtn").addEventListener("click", async () => {
      await fetch("/api/permissions/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }).catch(() => {});
      refreshTelemetry();
    });

    $("idleStayActiveBtn").addEventListener("click", async () => {
      await fetch("/api/host/keepalive", { method: "POST" }).catch(() => {});
      await closeDialogSmoothly(idleWarningDialog);
      state.idleWarningShown = false;
    });

    $("idleStopNowBtn").addEventListener("click", async () => {
      await fetch("/api/host/stop", { method: "POST" }).catch(() => {});
      await closeDialogSmoothly(idleWarningDialog);
    });

    $("closeIdleDialogBtn").addEventListener("click", () => closeDialogSmoothly(idleWarningDialog));
    $("closeDiagnoseBtn").addEventListener("click", () => closeDialogSmoothly(diagnoseDialog));

    $("copyBriefBtn").addEventListener("click", async () => {
      if (!state.lastDiagnoseBrief) return;
      await navigator.clipboard.writeText(state.lastDiagnoseBrief);
      $("copyBriefBtn").textContent = "Copied Upgrade Brief!";
      setTimeout(() => {
        $("copyBriefBtn").textContent = "Copy Upgrade Brief for Antigravity";
      }, 1800);
    });

    $("saveTestedLoraBtn").addEventListener("click", async () => {
      if (!state.lastInstalledLoraEntry) return;
      const resp = await fetch("/api/host/config/save-asset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ asset_type: "lora", entry: state.lastInstalledLoraEntry }),
      });
      if (resp.ok) {
        $("saveTestedLoraBtn").textContent = "Saved to config/loras.yaml ✓";
        loadHostConfig();
      }
    });

    // Form submission + Morphing Stop click
    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      if (!state.isStreaming) {
        sendMessage();
      }
    });

    sendBtn.addEventListener("click", () => {
      if (state.isStreaming) {
        stopActiveGeneration();
      }
    });

    // IME-safe Enter-to-submit (Modern Web Guidance: isComposing + Safari keyCode === 229 fallback)
    promptInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (event.isComposing || event.keyCode === 229) {
          return;
        }
        if (!state.isStreaming) {
          chatForm.requestSubmit();
        }
      }
    });

    promptInput.addEventListener("input", syncGrowableFallback);

    // Inline "+" attachment popover file trigger
    $("triggerFileUploadBtn").addEventListener("click", () => {
      const pop = $("composerAddPopover");
      if (pop && typeof pop.hidePopover === "function" && pop.matches(":popover-open")) {
        pop.hidePopover();
      }
      $("fileInput").click();
    });

    $("fileInput").addEventListener("change", (e) => {
      handleFiles(e.target.files);
      e.target.value = "";
    });

    promptInput.addEventListener("paste", (e) => {
      if (e.clipboardData && e.clipboardData.files && e.clipboardData.files.length) {
        handleFiles(e.clipboardData.files);
      }
    });

    const dropZone = $("dropZone");
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      handleFiles(e.dataTransfer.files);
    });

    installDialogFallbacks(diagnoseDialog);
    installDialogFallbacks(idleWarningDialog);
  }

  async function init() {
    wireEvents();
    try {
      const savedCollapsed = localStorage.getItem("omni_sidebar_collapsed") === "1";
      if (savedCollapsed || window.innerWidth <= 860) {
        setSidebarCollapsed(true);
      }
    } catch {
      // Ignore storage errors
    }

    try {
      state.threads = await dbGetAllThreads();
      if (state.threads.length) {
        state.currentThreadId = state.threads[0].id;
      }
      renderThreadList();
      renderChatFeed();
    } catch {
      renderChatFeed();
    }

    await loadHostConfig();
    await refreshTelemetry();
    setInterval(refreshTelemetry, 2000);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
