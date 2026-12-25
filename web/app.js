(function () {
  "use strict";

  var chatFeed = document.getElementById("chat-feed");
  var chatForm = document.getElementById("chat-form");
  var messageInput = document.getElementById("message-input");
  var sendBtn = document.getElementById("send-btn");
  var clearBtn = document.getElementById("clear-btn");
  var themeToggleBtn = document.getElementById("theme-toggle-btn");

  var connBadge = document.getElementById("conn-badge");
  var endpointBadge = document.getElementById("endpoint-badge");
  var paramsBadge = document.getElementById("params-badge");
  var datasetBadge = document.getElementById("dataset-badge");
  var dictBadge = document.getElementById("dict-badge");
  var deviceBadge = document.getElementById("device-badge");

  var tempSlider = document.getElementById("temperature-slider");
  var tempValue = document.getElementById("temperature-value");
  var topkSlider = document.getElementById("topk-slider");
  var topkValue = document.getElementById("topk-value");
  var tokensSlider = document.getElementById("tokens-slider");
  var tokensValue = document.getElementById("tokens-value");
  var autocorrectToggle = document.getElementById("autocorrect-toggle");
  var promptAutocorrectToggle = document.getElementById("prompt-autocorrect-toggle");
  var starterChips = document.getElementById("starter-chips");

  // Live Visualizer DOM elements
  var nnCanvas = document.getElementById("nn-canvas");
  var nnCtx = nnCanvas.getContext("2d");
  var neuronReadout = document.getElementById("neuron-readout");
  var inspectLatencyEl = document.getElementById("inspect-latency");
  var entropyBadge = document.getElementById("entropy-badge");
  var dictGateBar = document.getElementById("dict-gate-bar");
  var predContextLabel = document.getElementById("pred-context-label");
  var probListEl = document.getElementById("prob-list");
  var attnStripEl = document.getElementById("attn-strip");
  var headSelectorEl = document.getElementById("head-selector");

  var isGenerating = false;
  var selectedHead = "avg";
  var inspectTimer = null;
  var inspectSeq = 0;
  var replayTimer = null;

  // Live Neural Canvas State (6 layers x 12 neuron clusters)
  var NUM_COLS = 6;
  var NUM_ROWS = 12;
  var currentActivations = createZeroGrid(NUM_COLS, NUM_ROWS);
  var targetActivations = createZeroGrid(NUM_COLS, NUM_ROWS);
  var layerMeta = [
    { name: "Embed", active_ratio: 0 },
    { name: "Block 1", active_ratio: 0 },
    { name: "Block 2", active_ratio: 0 },
    { name: "Block 3", active_ratio: 0 },
    { name: "Block 4", active_ratio: 0 },
    { name: "Output", active_ratio: 0 }
  ];
  var latestState = null;
  var pulseProgress = 1.0; // 0..1 wave traveling left -> right on input change
  var lastPulseTime = 0;
  var hoveredNode = null;
  var nodePositions = [];

  var WARNING_LABELS = {
    whitespace_only_fallback: "whitespace-only prompt seeded with <bos>",
    prompt_truncated: "prompt truncated to last 4,000 chars",
    out_of_distribution_chars: "unknown characters mapped to <unk>"
  };

  function createZeroGrid(cols, rows) {
    var g = [];
    for (var c = 0; c < cols; c++) {
      var col = [];
      for (var r = 0; r < rows; r++) {
        col.push(0.08);
      }
      g.push(col);
    }
    return g;
  }

  function formatParams(count) {
    if (typeof count !== "number" || !Number.isFinite(count)) {
      return "-- params";
    }
    if (count >= 1000000) {
      return (count / 1000000).toFixed(2) + "M params";
    }
    if (count >= 1000) {
      return (count / 1000).toFixed(1) + "K params";
    }
    return String(count) + " params";
  }

  function formatDatasetName(raw) {
    if (raw === "tinyshakespeare") {
      return "TinyShakespeare";
    }
    return raw || "unknown dataset";
  }

  function syncSliderLabels() {
    tempValue.textContent = Number(tempSlider.value).toFixed(2);
    topkValue.textContent = String(parseInt(topkSlider.value, 10));
    tokensValue.textContent = String(parseInt(tokensSlider.value, 10));
  }

  function scrollFeedToBottom() {
    chatFeed.scrollTop = chatFeed.scrollHeight;
  }

  function appendMessage(role, text, options) {
    var opts = options || {};
    var row = document.createElement("div");
    row.className = "message-row " + role + (opts.isError ? " error" : "");

    var bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    row.appendChild(bubble);

    var metaItems = [];
    if (typeof opts.promptTokens === "number" && typeof opts.generatedTokens === "number") {
      metaItems.push(
        String(opts.promptTokens) + " prompt -> +" + String(opts.generatedTokens) + " tokens"
      );
    }
    if (typeof opts.tokensPerSec === "number") {
      metaItems.push(opts.tokensPerSec.toFixed(1) + " tok/s");
    }
    if (opts.autocorrectEnabled === true) {
      var fixCount = Array.isArray(opts.autocorrections) ? opts.autocorrections.length : 0;
      metaItems.push("dict fixes: " + String(fixCount));
    } else if (opts.autocorrectEnabled === false) {
      metaItems.push("dict layer: off");
    }

    var warnings = Array.isArray(opts.warnings) ? opts.warnings : [];
    if (metaItems.length > 0 || warnings.length > 0) {
      var meta = document.createElement("div");
      meta.className = "bubble-meta";

      if (metaItems.length > 0) {
        var statsSpan = document.createElement("span");
        statsSpan.textContent = metaItems.join(" | ");
        meta.appendChild(statsSpan);
      }

      warnings.forEach(function (code) {
        var pill = document.createElement("span");
        pill.className = "warn-pill";
        var label = WARNING_LABELS[code] || code;
        if (code === "out_of_distribution_chars" && typeof opts.unknownCharCount === "number") {
          label = String(opts.unknownCharCount) + " " + label;
        }
        pill.textContent = label;
        meta.appendChild(pill);
      });

      row.appendChild(meta);
    }

    if (Array.isArray(opts.autocorrections) && opts.autocorrections.length > 0) {
      var trail = document.createElement("div");
      trail.className = "rewrite-trail";
      opts.autocorrections.slice(0, 18).forEach(function (fix) {
        var chip = document.createElement("span");
        chip.className = "rewrite-pill";
        chip.title = "Post-space dictionary rewrite (edit distance " + fix.edit_distance + "), then recalculated next token";
        var oldS = document.createElement("s");
        oldS.textContent = fix.original;
        var arrow = document.createTextNode(" -> ");
        var newB = document.createElement("strong");
        newB.textContent = fix.corrected;
        chip.appendChild(oldS);
        chip.appendChild(arrow);
        chip.appendChild(newB);
        trail.appendChild(chip);
      });
      if (opts.autocorrections.length > 18) {
        var more = document.createElement("span");
        more.className = "rewrite-pill";
        more.textContent = "+" + String(opts.autocorrections.length - 18) + " more";
        trail.appendChild(more);
      }
      row.appendChild(trail);
    }

    chatFeed.appendChild(row);
    scrollFeedToBottom();
    return row;
  }

  function addWelcomeMessage() {
    appendMessage(
      "system",
      "Type in the box below (or click a starter prompt) to watch the 4-layer Transformer's neurons and next-token probability bars react live on every keystroke."
    );
  }

  function setBusy(busy) {
    isGenerating = busy;
    sendBtn.disabled = busy;
    sendBtn.textContent = busy ? "Generating..." : "Send";
  }

  // -------------------- LIVE NEURAL CANVAS RENDERER (PURE MONOCHROME B&W) --------------------

  function triggerSignalPulse() {
    pulseProgress = 0.0;
    lastPulseTime = performance.now();
  }

  function applyInspectionState(state, chosenGlyph) {
    latestState = state;
    if (Array.isArray(state.layers)) {
      NUM_COLS = state.layers.length;
      while (targetActivations.length < NUM_COLS) {
        targetActivations.push(new Array(NUM_ROWS).fill(0.05));
        currentActivations.push(new Array(NUM_ROWS).fill(0.05));
      }
      layerMeta = state.layers.map(function (l) {
        return {
          name: l.name || "Layer",
          kind: l.kind || "",
          active_ratio: typeof l.active_ratio === "number" ? l.active_ratio : 0,
          head_peaks: l.head_peaks || null
        };
      });
      for (var c = 0; c < NUM_COLS; c++) {
        var vals = state.layers[c].neurons || [];
        for (var r = 0; r < NUM_ROWS; r++) {
          targetActivations[c][r] = typeof vals[r] === "number" ? vals[r] : 0;
        }
      }
    }

    if (typeof state.latency_ms === "number") {
      inspectLatencyEl.textContent = state.latency_ms.toFixed(1) + " ms";
    }
    if (typeof state.entropy_bits === "number") {
      entropyBadge.textContent = "Entropy: " + state.entropy_bits.toFixed(2) + " bits";
    }

    triggerSignalPulse();
    renderDictionaryGate(state);
    renderAttentionStrip(state);
    renderNextTokenBars(state, chosenGlyph || state.chosen_token || null);
  }

  function renderDictionaryGate(state) {
    if (!dictGateBar) {
      return;
    }
    while (dictGateBar.firstChild) {
      dictGateBar.removeChild(dictGateBar.firstChild);
    }
    dictGateBar.classList.remove("rewritten");

    var wc = state && state.word_check;
    if (!wc || !wc.original_token) {
      dictGateBar.textContent = "Post-Space Dictionary Gate: type or step a space (␣) to validate last word.";
      return;
    }

    if (state.rewritten_message) {
      dictGateBar.classList.add("rewritten");
      dictGateBar.textContent =
        'Rewrote "' +
        wc.original_token +
        '" -> "' +
        wc.corrected_token +
        '" & recalculated next-token probabilities!';
      return;
    }

    if (wc.in_dictionary && !wc.changed) {
      dictGateBar.textContent =
        'Space check: "' + wc.original_token + '" is in English dictionary (valid).';
      return;
    }

    if (wc.changed) {
      dictGateBar.classList.add("rewritten");
      var infoSpan = document.createElement("span");
      infoSpan.textContent =
        'Space check: "' + wc.original_token + '" -> match "' + wc.corrected_token + '"';
      dictGateBar.appendChild(infoSpan);

      if (state.suggested_rewrite) {
        var fixBtn = document.createElement("button");
        fixBtn.type = "button";
        fixBtn.className = "mini-action-btn";
        fixBtn.textContent = "Rewrite & Recalculate";
        fixBtn.addEventListener("click", function () {
          messageInput.value = state.suggested_rewrite;
          messageInput.focus();
          runLiveInspect(false);
        });
        dictGateBar.appendChild(fixBtn);
      }
      return;
    }

    dictGateBar.textContent = 'Space check: "' + wc.original_token + '" checked.';
  }

  function renderAttentionStrip(state) {
    while (attnStripEl.firstChild) {
      attnStripEl.removeChild(attnStripEl.firstChild);
    }
    var tokens = (state && state.context_tokens) || [];
    var heads = (state && state.attention_heads) || [];
    if (tokens.length === 0) {
      return;
    }

    var weights = new Array(tokens.length).fill(0);
    if (heads.length > 0) {
      if (selectedHead === "avg") {
        for (var h = 0; h < heads.length; h++) {
          for (var i = 0; i < tokens.length; i++) {
            weights[i] += (heads[h][i] || 0) / heads.length;
          }
        }
      } else {
        var hIdx = parseInt(selectedHead, 10) || 0;
        var row = heads[Math.min(hIdx, heads.length - 1)] || [];
        for (var j = 0; j < tokens.length; j++) {
          weights[j] = row[j] || 0;
        }
      }
    }

    var maxW = Math.max.apply(null, weights.concat([0.001]));
    var inverted = document.body.classList.contains("theme-inverted");

    for (var t = 0; t < tokens.length; t++) {
      var w = weights[t];
      var norm = Math.min(1, w / maxW);
      var chip = document.createElement("div");
      chip.className = "attn-chip";

      // Pure grayscale ink fill proportional to attention weight
      var shade = inverted
        ? Math.round(18 + norm * 225)
        : Math.round(252 - norm * 238);
      chip.style.backgroundColor = "rgb(" + shade + "," + shade + "," + shade + ")";
      var fgDark = shade > 132;
      chip.style.color = fgDark ? "#0a0a0a" : "#ffffff";
      chip.style.borderColor = norm > 0.55 ? (inverted ? "#ffffff" : "#0a0a0a") : "";

      var glyphSpan = document.createElement("span");
      glyphSpan.textContent = tokens[t].display;
      var pctSmall = document.createElement("small");
      pctSmall.textContent = Math.round(w * 100) + "%";

      chip.appendChild(glyphSpan);
      chip.appendChild(pctSmall);
      attnStripEl.appendChild(chip);
    }
  }

  function renderNextTokenBars(state, chosenGlyph) {
    while (probListEl.firstChild) {
      probListEl.removeChild(probListEl.firstChild);
    }
    var preds = (state && state.top_predictions) || [];
    var ctxTokens = (state && state.context_tokens) || [];
    if (ctxTokens.length > 0) {
      var tailPreview = ctxTokens
        .slice(-14)
        .map(function (t) { return t.display; })
        .join("");
      predContextLabel.textContent =
        'Context tail "' + tailPreview + '" -> click any bar to append token:';
    }

    preds.forEach(function (item) {
      var pct = (item.prob * 100).toFixed(1);
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "prob-row" + (chosenGlyph && item.display === chosenGlyph ? " chosen" : "");
      btn.title =
        "Token " + item.display + " (id " + item.token_id + ", logit " + item.logit + ") — click to append";

      var glyph = document.createElement("span");
      glyph.className = "prob-glyph";
      glyph.textContent = item.display;

      var track = document.createElement("div");
      track.className = "prob-bar-track";
      var fill = document.createElement("div");
      fill.className = "prob-bar-fill";
      fill.style.width = Math.max(1.2, item.prob * 100).toFixed(1) + "%";
      track.appendChild(fill);

      var pctSpan = document.createElement("span");
      pctSpan.className = "prob-pct";
      pctSpan.textContent = pct + "%";

      btn.appendChild(glyph);
      btn.appendChild(track);
      btn.appendChild(pctSpan);

      btn.addEventListener("click", function () {
        if (isGenerating) {
          return;
        }
        var tokStr = item.token;
        if (tokStr === "<bos>" || tokStr === "<eos>" || tokStr === "<unk>") {
          return;
        }
        messageInput.value = messageInput.value + tokStr;
        messageInput.focus();
        var isWordBoundary = tokStr === " " || tokStr === "\n" || tokStr === "\t";
        var shouldAutoFix = Boolean(
          isWordBoundary && autocorrectToggle && autocorrectToggle.checked
        );
        scheduleLiveInspect(10, shouldAutoFix);
      });

      probListEl.appendChild(btn);
    });
  }

  function drawNeuralCanvas(now) {
    var dpr = window.devicePixelRatio || 1;
    var cssW = 410;
    var cssH = 236;
    if (nnCanvas.width !== Math.round(cssW * dpr) || nnCanvas.height !== Math.round(cssH * dpr)) {
      nnCanvas.width = Math.round(cssW * dpr);
      nnCanvas.height = Math.round(cssH * dpr);
    }
    nnCtx.save();
    nnCtx.scale(dpr, dpr);

    var inverted = document.body.classList.contains("theme-inverted");
    nnCtx.fillStyle = inverted ? "#0d0d0d" : "#fcfcfc";
    nnCtx.fillRect(0, 0, cssW, cssH);

    // Smoothly interpolate neuron intensities toward targetActivations
    var cols = Math.min(NUM_COLS, targetActivations.length);
    for (var c = 0; c < cols; c++) {
      for (var r = 0; r < NUM_ROWS; r++) {
        var cur = currentActivations[c][r];
        var tgt = targetActivations[c][r];
        currentActivations[c][r] = cur + (tgt - cur) * 0.24;
      }
    }

    if (pulseProgress < 1.0) {
      pulseProgress = Math.min(1.0, (now - lastPulseTime) / 460.0);
    }

    var padLeft = 32;
    var padRight = 32;
    var padTop = 28;
    var padBottom = 16;
    var usableW = cssW - padLeft - padRight;
    var usableH = cssH - padTop - padBottom;

    nodePositions = [];
    for (var colIdx = 0; colIdx < cols; colIdx++) {
      var x = padLeft + (colIdx / Math.max(1, cols - 1)) * usableW;
      var colNodes = [];
      for (var rowIdx = 0; rowIdx < NUM_ROWS; rowIdx++) {
        var y = padTop + ((rowIdx + 0.5) / NUM_ROWS) * usableH;
        colNodes.push({ x: x, y: y, val: currentActivations[colIdx][rowIdx] });
      }
      nodePositions.push(colNodes);
    }

    // 1. Draw monochrome synaptic edges between adjacent layers
    for (var l = 0; l < cols - 1; l++) {
      var leftNodes = nodePositions[l];
      var rightNodes = nodePositions[l + 1];
      var segStart = l / (cols - 1);
      var segEnd = (l + 1) / (cols - 1);
      var localPulse = (pulseProgress - segStart) / (segEnd - segStart);

      for (var i = 0; i < NUM_ROWS; i++) {
        var a1 = leftNodes[i].val;
        // Connect each cluster to nearby clusters + strongest pathways cleanly
        for (var j = 0; j < NUM_ROWS; j++) {
          if ((i + j) % 2 !== 0 && Math.abs(i - j) > 1) {
            continue;
          }
          var a2 = rightNodes[j].val;
          var strength = a1 * a2;
          if (strength < 0.06) {
            continue;
          }
          var alpha = Math.min(0.68, 0.04 + strength * 0.58);
          nnCtx.beginPath();
          nnCtx.moveTo(leftNodes[i].x, leftNodes[i].y);
          nnCtx.lineTo(rightNodes[j].x, rightNodes[j].y);
          nnCtx.lineWidth = 0.45 + strength * 1.45;
          nnCtx.strokeStyle = inverted
            ? "rgba(255,255,255," + alpha.toFixed(3) + ")"
            : "rgba(10,10,10," + alpha.toFixed(3) + ")";
          nnCtx.stroke();

          // Travelling monochrome signal pulse bead along strong active pathways
          if (pulseProgress < 1.0 && localPulse >= 0 && localPulse <= 1 && strength > 0.36) {
            var px = leftNodes[i].x + (rightNodes[j].x - leftNodes[i].x) * localPulse;
            var py = leftNodes[i].y + (rightNodes[j].y - leftNodes[i].y) * localPulse;
            nnCtx.beginPath();
            nnCtx.arc(px, py, 1.9, 0, Math.PI * 2);
            nnCtx.fillStyle = inverted ? "#ffffff" : "#0a0a0a";
            nnCtx.fill();
          }
        }
      }
    }

    // 2. Draw column headers & neuron circles
    nnCtx.font = "700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    nnCtx.textAlign = "center";

    for (var cl = 0; cl < cols; cl++) {
      var meta = layerMeta[cl] || { name: "L" + cl };
      nnCtx.fillStyle = inverted ? "#b5b5b5" : "#4a4a4a";
      nnCtx.fillText(meta.name, nodePositions[cl][0].x, 14);

      for (var rn = 0; rn < NUM_ROWS; rn++) {
        var nd = nodePositions[cl][rn];
        var v = Math.max(0, Math.min(1, nd.val));
        var radius = 5.2 + v * 1.8;

        // Monochrome fill: hollow paper -> solid ink as activation approaches 1.0
        var lum = inverted
          ? Math.round(16 + v * 239)
          : Math.round(255 - v * 245);

        nnCtx.beginPath();
        nnCtx.arc(nd.x, nd.y, radius, 0, Math.PI * 2);
        nnCtx.fillStyle = "rgb(" + lum + "," + lum + "," + lum + ")";
        nnCtx.fill();
        nnCtx.lineWidth = v > 0.72 ? 1.6 : 1.0;
        nnCtx.strokeStyle = inverted ? "#e5e5e5" : "#141414";
        nnCtx.stroke();

        // Crisp outer halo ring on peak-firing or hovered neurons
        var isHovered = hoveredNode && hoveredNode.col === cl && hoveredNode.row === rn;
        if (v > 0.86 || isHovered) {
          nnCtx.beginPath();
          nnCtx.arc(nd.x, nd.y, radius + 2.6, 0, Math.PI * 2);
          nnCtx.lineWidth = isHovered ? 1.5 : 0.8;
          nnCtx.strokeStyle = inverted ? "rgba(255,255,255,0.75)" : "rgba(10,10,10,0.7)";
          nnCtx.stroke();
        }
      }
    }

    nnCtx.restore();
    requestAnimationFrame(drawNeuralCanvas);
  }

  nnCanvas.addEventListener("mousemove", function (evt) {
    if (nodePositions.length === 0) {
      return;
    }
    var rect = nnCanvas.getBoundingClientRect();
    var mx = ((evt.clientX - rect.left) / rect.width) * 410;
    var my = ((evt.clientY - rect.top) / rect.height) * 236;

    var found = null;
    for (var c = 0; c < nodePositions.length; c++) {
      for (var r = 0; r < nodePositions[c].length; r++) {
        var n = nodePositions[c][r];
        var dx = mx - n.x;
        var dy = my - n.y;
        if (dx * dx + dy * dy <= 85) {
          found = { col: c, row: r, val: targetActivations[c][r] };
          break;
        }
      }
      if (found) break;
    }

    hoveredNode = found;
    if (found) {
      var m = layerMeta[found.col] || { name: "Layer " + found.col, active_ratio: 0 };
      var extra = m.head_peaks
        ? " | Head peaks: [" + m.head_peaks.map(function (p) { return p.toFixed(2); }).join(", ") + "]"
        : "";
      neuronReadout.textContent =
        m.name +
        " · Cluster #" +
        (found.row + 1) +
        " · Firing: " +
        (found.val * 100).toFixed(1) +
        "% · Layer active: " +
        Math.round((m.active_ratio || 0) * 100) +
        "%" +
        extra;
    }
  });

  nnCanvas.addEventListener("mouseleave", function () {
    hoveredNode = null;
  });

  // -------------------- LIVE /api/inspect & /api/chat WIRING --------------------

  function scheduleLiveInspect(delayMs, applySpaceAutocorrect) {
    if (inspectTimer) {
      clearTimeout(inspectTimer);
    }
    var doApply = Boolean(applySpaceAutocorrect);
    inspectTimer = setTimeout(function () {
      runLiveInspect(doApply);
    }, typeof delayMs === "number" ? delayMs : 45);
  }

  async function runLiveInspect(applySpaceAutocorrect) {
    if (isGenerating) {
      return;
    }
    var seq = ++inspectSeq;
    var text = messageInput.value;
    try {
      var resp = await fetch("/api/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          temperature: parseFloat(tempSlider.value),
          top_k: parseInt(topkSlider.value, 10),
          apply_space_autocorrect: Boolean(applySpaceAutocorrect)
        })
      });
      if (!resp.ok || seq !== inspectSeq) {
        return;
      }
      var state = await resp.json();
      if (typeof state.rewritten_message === "string" && messageInput.value === text) {
        messageInput.value = state.rewritten_message;
      }
      applyInspectionState(state, null);
    } catch (_err) {
      // Quietly ignore transient typing errors
    }
  }

  function playGenerationTraceFrames(frames) {
    if (replayTimer) {
      clearInterval(replayTimer);
      replayTimer = null;
    }
    if (!Array.isArray(frames) || frames.length === 0) {
      return;
    }
    var idx = 0;
    applyInspectionState(frames[0], frames[0].chosen_token || null);
    if (frames.length === 1) {
      return;
    }
    replayTimer = setInterval(function () {
      idx += 1;
      if (idx >= frames.length) {
        clearInterval(replayTimer);
        replayTimer = null;
        return;
      }
      applyInspectionState(frames[idx], frames[idx].chosen_token || null);
    }, 210);
  }

  async function loadHealth() {
    try {
      var resp = await fetch("/api/health", { cache: "no-store" });
      if (!resp.ok) {
        throw new Error("Health check failed with HTTP " + resp.status);
      }
      var data = await resp.json();

      connBadge.textContent = "Connected";
      connBadge.className = "pill pill-status ok";

      if (data.host && data.port) {
        endpointBadge.textContent = String(data.host) + ":" + String(data.port);
      }
      if (typeof data.param_count === "number") {
        paramsBadge.textContent = formatParams(data.param_count);
      }
      datasetBadge.textContent = formatDatasetName(data.dataset);
      if (dictBadge && typeof data.dictionary_words === "number") {
        dictBadge.textContent = "Dict: " + (data.dictionary_words / 1000).toFixed(1) + "K words";
      }
      deviceBadge.textContent = "device: " + String(data.device || "unknown");

      if (typeof data.vocab_size === "number" && data.vocab_size >= 5) {
        topkSlider.max = String(data.vocab_size);
        if (parseInt(topkSlider.value, 10) > data.vocab_size) {
          topkSlider.value = String(data.vocab_size);
          syncSliderLabels();
        }
      }

      // Initial live neural snapshot on page load
      runLiveInspect();
    } catch (_err) {
      connBadge.textContent = "Disconnected";
      connBadge.className = "pill pill-status error";
      appendMessage(
        "system",
        "Could not connect to /api/health. Make sure server.py is running on 127.0.0.1.",
        { isError: true }
      );
    }
  }

  async function sendMessage(rawText) {
    if (isGenerating) {
      return;
    }

    if (rawText.length === 0) {
      appendMessage("system", "Please enter at least one character before sending.", {
        isError: true
      });
      return;
    }

    appendMessage("user", rawText);
    setBusy(true);

    try {
      var acEnabled = autocorrectToggle ? Boolean(autocorrectToggle.checked) : true;
      var resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: rawText,
          temperature: parseFloat(tempSlider.value),
          top_k: parseInt(topkSlider.value, 10),
          max_new_tokens: parseInt(tokensSlider.value, 10),
          autocorrect: acEnabled,
          include_inspection: true
        })
      });

      var data = await resp.json();
      if (!resp.ok) {
        appendMessage(
          "system",
          data && data.error ? String(data.error) : "Server returned HTTP " + resp.status,
          { isError: true }
        );
        return;
      }

      var replyText =
        typeof data.reply === "string" && data.reply.length > 0
          ? data.reply
          : "(no printable continuation generated)";

      appendMessage("assistant", replyText, {
        promptTokens: data.prompt_tokens,
        generatedTokens: data.generated_tokens,
        tokensPerSec: data.tokens_per_sec,
        warnings: data.warnings,
        unknownCharCount: data.unknown_char_count,
        autocorrectEnabled: data.autocorrect_enabled,
        autocorrections: data.autocorrections
      });

      if (Array.isArray(data.trace_frames) && data.trace_frames.length > 0) {
        playGenerationTraceFrames(data.trace_frames);
      }
    } catch (_err) {
      appendMessage("system", "Network error while contacting /api/chat.", {
        isError: true
      });
    } finally {
      setBusy(false);
      messageInput.focus();
    }
  }

  // Event Listeners
  messageInput.addEventListener("input", function () {
    if (replayTimer) {
      clearInterval(replayTimer);
      replayTimer = null;
    }
    var val = messageInput.value;
    var endsSpace = val.endsWith(" ") || val.endsWith("\n");
    var autoPromptFix = Boolean(
      endsSpace && promptAutocorrectToggle && promptAutocorrectToggle.checked
    );
    scheduleLiveInspect(40, autoPromptFix);
  });

  tempSlider.addEventListener("input", function () {
    syncSliderLabels();
    scheduleLiveInspect(35);
  });

  topkSlider.addEventListener("input", function () {
    syncSliderLabels();
    scheduleLiveInspect(35);
  });

  tokensSlider.addEventListener("input", syncSliderLabels);

  headSelectorEl.addEventListener("click", function (event) {
    var tab = event.target.closest("button.head-tab");
    if (!tab) return;
    selectedHead = tab.getAttribute("data-head") || "avg";
    headSelectorEl.querySelectorAll(".head-tab").forEach(function (b) {
      b.classList.toggle("active", b === tab);
    });
    if (latestState) {
      renderAttentionStrip(latestState);
    }
  });

  themeToggleBtn.addEventListener("click", function () {
    document.body.classList.toggle("theme-inverted");
    if (latestState) {
      renderAttentionStrip(latestState);
    }
  });

  chatForm.addEventListener("submit", function (event) {
    event.preventDefault();
    var text = messageInput.value;
    if (text.length === 0) {
      sendMessage("");
      return;
    }
    messageInput.value = "";
    sendMessage(text);
  });

  messageInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      chatForm.requestSubmit();
    }
  });

  clearBtn.addEventListener("click", function () {
    while (chatFeed.firstChild) {
      chatFeed.removeChild(chatFeed.firstChild);
    }
    addWelcomeMessage();
    messageInput.value = "";
    messageInput.focus();
    scheduleLiveInspect(20);
  });

  starterChips.addEventListener("click", function (event) {
    var btn = event.target.closest("button.chip");
    if (!btn) {
      return;
    }
    var promptText = btn.getAttribute("data-prompt") || "";
    if (isGenerating) {
      messageInput.value = promptText;
      messageInput.focus();
      return;
    }
    sendMessage(promptText);
  });

  syncSliderLabels();
  addWelcomeMessage();
  requestAnimationFrame(drawNeuralCanvas);
  loadHealth();
})();
