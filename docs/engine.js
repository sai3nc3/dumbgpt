/**
 * docs/engine.js — 100% In-Browser Float32Array Mini-GPT + Post-Space Autocorrect Engine
 *
 * Runs the trained 812,672-parameter 4-layer causal Transformer (`RMSNorm` +
 * 4-head `CausalSelfAttention` with incremental KV-cache + exact `GELU` MLP +
 * weight-tied `lm_head`) and the 9.5K-word SymSpell/Damerau-Levenshtein
 * post-space dictionary autocorrector directly inside the visitor's browser
 * for serverless GitHub Pages hosting.
 */
(function (global) {
  "use strict";

  var MAX_PROMPT_CHARS = 4000;

  var KNOWN_CONTRACTIONS = new Set([
    "aren't", "can't", "couldn't", "didn't", "doesn't", "don't", "e'er",
    "hadn't", "hasn't", "haven't", "he'd", "he'll", "he's", "here's", "how's",
    "i'd", "i'll", "i'm", "i've", "isn't", "it'd", "it'll", "it's", "let's",
    "ne'er", "o'er", "shan't", "she'd", "she'll", "she's", "shouldn't",
    "that's", "there's", "they'd", "they'll", "they're", "they've", "'tis",
    "'twas", "wasn't", "we'd", "we'll", "we're", "we've", "weren't", "what's",
    "where's", "who's", "won't", "wouldn't", "you'd", "you'll", "you're", "you've"
  ]);

  function displayTokenGlyph(tokStr) {
    if (tokStr === "\n") return "↵";
    if (tokStr === " ") return "␣";
    if (tokStr === "\t") return "⇥";
    return tokStr;
  }

  // Exact Abramowitz & Stegun 7.1.26 erf(x) (max error 1.5e-7) for PyTorch nn.GELU parity
  function erf(x) {
    var sign = x < 0 ? -1.0 : 1.0;
    var ax = Math.abs(x);
    var t = 1.0 / (1.0 + 0.3275911 * ax);
    var poly =
      (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
        0.254829592) *
        t) *
      Math.exp(-ax * ax);
    return sign * (1.0 - poly);
  }

  function geluExact(x) {
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865475));
  }

  // -------------------- TOKENIZER --------------------

  function CharTokenizerJS(tokPayload) {
    this.specialTokens = tokPayload.special_tokens || ["<unk>", "<bos>", "<eos>"];
    this.chars = tokPayload.chars || [];
    this.idToToken = this.specialTokens.concat(this.chars);
    this.vocabSize = this.idToToken.length;
    this.unkId = 0;
    this.bosId = 1;
    this.eosId = 2;
    this.charToId = new Map();
    var offset = this.specialTokens.length;
    for (var i = 0; i < this.chars.length; i++) {
      this.charToId.set(this.chars[i], i + offset);
    }
  }

  CharTokenizerJS.prototype.countUnknowns = function (text) {
    var unk = 0;
    for (var ch of text) {
      if (!this.charToId.has(ch)) unk++;
    }
    return unk;
  };

  CharTokenizerJS.prototype.encode = function (text) {
    var ids = [];
    for (var ch of text) {
      ids.push(this.charToId.has(ch) ? this.charToId.get(ch) : this.unkId);
    }
    return ids;
  };

  CharTokenizerJS.prototype.decode = function (ids, skipSpecial) {
    if (skipSpecial === undefined) skipSpecial = true;
    var out = [];
    var specLen = this.specialTokens.length;
    for (var i = 0; i < ids.length; i++) {
      var id = ids[i];
      if (id < 0 || id >= this.vocabSize) continue;
      if (skipSpecial && id < specLen) continue;
      out.push(this.idToToken[id]);
    }
    return out.join("");
  };

  // -------------------- LIGHTWEIGHT AUTOCORRECTOR --------------------

  function isAlphaChar(ch) {
    var c = ch.charCodeAt(0);
    return (c >= 65 && c <= 90) || (c >= 97 && c <= 122);
  }

  function isAlphaWord(s) {
    if (!s) return false;
    for (var i = 0; i < s.length; i++) {
      if (!isAlphaChar(s[i])) return false;
    }
    return true;
  }

  function applyCasing(template, targetLower) {
    if (!template || !targetLower) return targetLower;
    if (targetLower === "i" && template[0] === template[0].toUpperCase() && isAlphaChar(template[0])) {
      return "I";
    }
    if (template.length > 1 && template === template.toUpperCase() && isAlphaWord(template)) {
      return targetLower.toUpperCase();
    }
    if (isAlphaChar(template[0]) && template[0] === template[0].toUpperCase()) {
      return targetLower[0].toUpperCase() + targetLower.slice(1);
    }
    return targetLower;
  }

  function damerauLevenshtein(a, b, maxDist) {
    if (a === b) return 0;
    var la = a.length;
    var lb = b.length;
    if (Math.abs(la - lb) > maxDist) return maxDist + 1;
    if (la === 0) return lb;
    if (lb === 0) return la;

    var prev2 = null;
    var prev1 = new Array(lb + 1);
    for (var j = 0; j <= lb; j++) prev1[j] = j;

    for (var i = 1; i <= la; i++) {
      var cur = new Array(lb + 1);
      cur[0] = i;
      var rowMin = cur[0];
      var ca = a.charCodeAt(i - 1);
      for (var k = 1; k <= lb; k++) {
        var cb = b.charCodeAt(k - 1);
        var cost = ca === cb ? 0 : 1;
        var val = Math.min(prev1[k] + 1, cur[k - 1] + 1, prev1[k - 1] + cost);
        if (i > 1 && k > 1 && ca === b.charCodeAt(k - 2) && a.charCodeAt(i - 2) === cb) {
          val = Math.min(val, prev2[k - 2] + 1);
        }
        cur[k] = val;
        if (val < rowMin) rowMin = val;
      }
      if (rowMin > maxDist) return maxDist + 1;
      prev2 = prev1;
      prev1 = cur;
    }
    return prev1[lb];
  }

  function generateDeletes1(w) {
    var out = new Set();
    for (var i = 0; i < w.length; i++) {
      out.add(w.slice(0, i) + w.slice(i + 1));
    }
    return out;
  }

  function generateDeletes2(w) {
    var out = new Set();
    for (var i = 0; i < w.length; i++) {
      var d1 = w.slice(0, i) + w.slice(i + 1);
      for (var j = i; j < d1.length; j++) {
        out.add(d1.slice(0, j) + d1.slice(j + 1));
      }
    }
    return out;
  }

  function bigramDiceSimilarity(a, b) {
    if (a === b) return 1.0;
    if (a.length < 2 || b.length < 2) {
      return a[0] === b[0] ? 0.5 : 0.0;
    }
    var bgA = new Map();
    for (var i = 0; i < a.length - 1; i++) {
      var bg = a.slice(i, i + 2);
      bgA.set(bg, (bgA.get(bg) || 0) + 1);
    }
    var matches = 0;
    for (var j = 0; j < b.length - 1; j++) {
      var bg2 = b.slice(j, j + 2);
      var cnt = bgA.get(bg2) || 0;
      if (cnt > 0) {
        matches++;
        bgA.set(bg2, cnt - 1);
      }
    }
    return (2.0 * matches) / (a.length - 1 + (b.length - 1));
  }

  function LightweightAutocorrectorJS(dictText) {
    this.wordFreq = new Map();
    var lines = (dictText || "").split("\n");
    var entries = [];
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i].trim();
      if (!line) continue;
      var sp = line.indexOf(" ");
      var w = (sp === -1 ? line : line.slice(0, sp)).toLowerCase();
      var f = sp === -1 ? 1 : parseInt(line.slice(sp + 1), 10) || 1;
      if (isAlphaWord(w)) {
        this.wordFreq.set(w, f);
        entries.push([w, f]);
      }
    }
    entries.sort(function (a, b) {
      return b[1] - a[1] || (a[0] < b[0] ? -1 : 1);
    });
    this.topWords = entries.slice(0, 2500).map(function (e) { return e[0]; });
    this.deletes1 = new Map();
    this.deletes2 = new Map();

    for (var eIdx = 0; eIdx < entries.length; eIdx++) {
      var word = entries[eIdx][0];
      var wlen = word.length;
      if (wlen >= 2) {
        var d1s = generateDeletes1(word);
        for (var d1 of d1s) {
          var b1 = this.deletes1.get(d1);
          if (!b1) this.deletes1.set(d1, [word]);
          else if (b1.length < 24) b1.push(word);
        }
      }
      if (wlen >= 3 && wlen <= 12) {
        var d2s = generateDeletes2(word);
        for (var d2 of d2s) {
          var b2 = this.deletes2.get(d2);
          if (!b2) this.deletes2.set(d2, [word]);
          else if (b2.length < 16) b2.push(word);
        }
      }
    }
  }

  LightweightAutocorrectorJS.prototype.isKnownWord = function (word) {
    var wl = word.toLowerCase();
    if (this.wordFreq.has(wl) || KNOWN_CONTRACTIONS.has(wl)) return true;
    if (wl.endsWith("'s") && wl.length > 2 && this.wordFreq.has(wl.slice(0, -2))) return true;
    return false;
  };

  LightweightAutocorrectorJS.prototype._findBestAlphaMatch = function (rawAlpha, allowedChars, maxWordLen) {
    var self = this;
    var w = rawAlpha.toLowerCase();
    if (this.isKnownWord(w)) return { word: w, dist: 0, inDict: true };

    function fits(cand) {
      if (typeof maxWordLen === "number" && cand.length > maxWordLen) return false;
      if (allowedChars) {
        var cased = applyCasing(rawAlpha, cand);
        for (var i = 0; i < cased.length; i++) {
          if (!allowedChars.has(cased[i])) return false;
        }
      }
      return true;
    }

    var col1 = w.replace(/(.)\1{2,}/g, "$1");
    var col2 = w.replace(/(.)\1{2,}/g, "$1$1");
    if (col1 !== w && this.wordFreq.has(col1) && fits(col1)) {
      return { word: col1, dist: Math.max(1, Math.abs(w.length - col1.length)), inDict: false };
    }
    if (col2 !== w && this.wordFreq.has(col2) && fits(col2)) {
      return { word: col2, dist: Math.max(1, Math.abs(w.length - col2.length)), inDict: false };
    }

    var cands = new Set();
    var addList = function (arr) {
      if (!arr) return;
      for (var i = 0; i < arr.length; i++) cands.add(arr[i]);
    };

    addList(this.deletes1.get(w));
    addList(this.deletes2.get(w));

    if (w.length >= 2) {
      for (var d1 of generateDeletes1(w)) {
        if (this.wordFreq.has(d1)) cands.add(d1);
        addList(this.deletes1.get(d1));
        addList(this.deletes2.get(d1));
      }
    }
    if (w.length >= 3 && w.length <= 13) {
      for (var d2 of generateDeletes2(w)) {
        if (this.wordFreq.has(d2)) cands.add(d2);
        addList(this.deletes1.get(d2));
        addList(this.deletes2.get(d2));
      }
    }

    var bestWord = null;
    var bestDist = 99;
    var bestScore = -1e9;

    for (var cand of cands) {
      if (!fits(cand)) continue;
      var dist = damerauLevenshtein(w, cand, 2);
      if (dist > 2) continue;
      var freq = self.wordFreq.get(cand) || 1;
      var score =
        -10.0 * dist +
        (cand[0] === w[0] ? 1.8 : 0.0) +
        (cand[cand.length - 1] === w[w.length - 1] ? 0.6 : 0.0) -
        0.2 * Math.abs(cand.length - w.length) +
        Math.log10(freq + 1.0);
      if (score > bestScore) {
        bestScore = score;
        bestWord = cand;
        bestDist = dist;
      }
    }

    if (bestWord !== null) {
      return { word: bestWord, dist: bestDist, inDict: false };
    }

    // Tier-3 fallback for 3+ edit hallucinations
    var bestFb = null;
    var bestFbScore = -1e9;
    for (var t = 0; t < this.topWords.length; t++) {
      var cw = this.topWords[t];
      if (Math.abs(cw.length - w.length) > 3 || !fits(cw)) continue;
      var sim = bigramDiceSimilarity(w, cw);
      var fq = this.wordFreq.get(cw) || 1;
      var fbScore = sim * 5.0 + (cw[0] === w[0] ? 0.9 : 0.0) + 0.25 * Math.log10(fq + 1.0);
      if (fbScore > bestFbScore) {
        bestFbScore = fbScore;
        bestFb = cw;
      }
    }
    if (bestFb !== null) {
      var dEst = damerauLevenshtein(w, bestFb, Math.max(w.length, bestFb.length));
      return { word: bestFb, dist: Math.max(1, dEst), inDict: false };
    }

    return { word: w, dist: 0, inDict: false };
  };

  LightweightAutocorrectorJS.prototype.correctToken = function (rawToken, allowedChars, maxTokenLen) {
    if (!rawToken) {
      return {
        original_token: "", corrected_token: "", original_word: "", corrected_word: "",
        changed: false, in_dictionary: true, edit_distance: 0
      };
    }

    var n = rawToken.length;
    var start = 0;
    while (start < n && !isAlphaChar(rawToken[start])) {
      var tailLower = rawToken.slice(start).toLowerCase();
      if (rawToken[start] === "'" && (tailLower.startsWith("'tis") || tailLower.startsWith("'twas"))) {
        break;
      }
      start++;
    }
    var end = n;
    while (end > start && !isAlphaChar(rawToken[end - 1])) {
      end--;
    }
    if (start >= end) {
      return {
        original_token: rawToken, corrected_token: rawToken, original_word: "", corrected_word: "",
        changed: false, in_dictionary: true, edit_distance: 0
      };
    }

    var leading = rawToken.slice(0, start);
    var core = rawToken.slice(start, end);
    var trailing = rawToken.slice(end);

    if (/\d/.test(core)) {
      return {
        original_token: rawToken, corrected_token: rawToken, original_word: core, corrected_word: core,
        changed: false, in_dictionary: true, edit_distance: 0
      };
    }

    var coreLower = core.toLowerCase();
    if (KNOWN_CONTRACTIONS.has(coreLower) || this.wordFreq.has(coreLower)) {
      return {
        original_token: rawToken, corrected_token: rawToken, original_word: core, corrected_word: core,
        changed: false, in_dictionary: true, edit_distance: 0
      };
    }

    var maxCoreLen = typeof maxTokenLen === "number"
      ? Math.max(1, maxTokenLen - leading.length - trailing.length)
      : undefined;

    if (coreLower.endsWith("'s") && core.length > 2 && isAlphaWord(core.slice(0, -2))) {
      var stem = core.slice(0, -2);
      var suffix = core.slice(-2);
      var stemMax = typeof maxCoreLen === "number" && maxCoreLen > 2 ? maxCoreLen - 2 : undefined;
      var mStem = this._findBestAlphaMatch(stem, allowedChars, stemMax);
      if (mStem.inDict) {
        return {
          original_token: rawToken, corrected_token: rawToken, original_word: core, corrected_word: core,
          changed: false, in_dictionary: true, edit_distance: 0
        };
      }
      var fixedCore = applyCasing(stem, mStem.word) + suffix;
      var reb = leading + fixedCore + trailing;
      if (typeof maxTokenLen === "number" && reb.length > maxTokenLen) {
        return {
          original_token: rawToken, corrected_token: rawToken, original_word: core, corrected_word: core,
          changed: false, in_dictionary: false, edit_distance: 0
        };
      }
      return {
        original_token: rawToken, corrected_token: reb, original_word: core, corrected_word: fixedCore,
        changed: reb !== rawToken, in_dictionary: false, edit_distance: mStem.dist
      };
    }

    var alphaOnly = isAlphaWord(core) ? core : core.replace(/[^A-Za-z]/g, "");
    if (!alphaOnly) {
      return {
        original_token: rawToken, corrected_token: rawToken, original_word: core, corrected_word: core,
        changed: false, in_dictionary: true, edit_distance: 0
      };
    }

    var match = this._findBestAlphaMatch(alphaOnly, allowedChars, maxCoreLen);
    if (match.inDict && isAlphaWord(core)) {
      return {
        original_token: rawToken, corrected_token: rawToken, original_word: core, corrected_word: core,
        changed: false, in_dictionary: true, edit_distance: 0
      };
    }
    var correctedCore = applyCasing(alphaOnly, match.word);
    var rebuilt = leading + correctedCore + trailing;
    if (typeof maxTokenLen === "number" && rebuilt.length > maxTokenLen) {
      return {
        original_token: rawToken, corrected_token: rawToken, original_word: core, corrected_word: core,
        changed: false, in_dictionary: false, edit_distance: 0
      };
    }
    return {
      original_token: rawToken,
      corrected_token: rebuilt,
      original_word: core,
      corrected_word: correctedCore,
      changed: rebuilt !== rawToken,
      in_dictionary: false,
      edit_distance: Math.max(1, match.dist)
    };
  };

  LightweightAutocorrectorJS.prototype.correctLastWordAfterSpace = function (text, allowedChars, maxTotalLen) {
    var m = /(\S+)([ \n\t])$/.exec(text);
    if (!m) return { text: text, event: null };
    var rawTok = m[1];
    var delim = m[2];
    var prefix = text.slice(0, m.index);
    var maxTokLen;
    if (typeof maxTotalLen === "number") {
      maxTokLen = maxTotalLen - prefix.length - delim.length;
      if (maxTokLen <= 0) return { text: text, event: null };
    }
    var ev = this.correctToken(rawTok, allowedChars, maxTokLen);
    if (!ev.changed) return { text: text, event: ev };
    return { text: prefix + ev.corrected_token + delim, event: ev };
  };

  // -------------------- FLOAT32ARRAY TRANSFORMER WITH KV-CACHE --------------------

  function rmsNorm(out, x, weight, dim) {
    var ss = 0.0;
    for (var i = 0; i < dim; i++) {
      ss += x[i] * x[i];
    }
    var invRms = 1.0 / Math.sqrt(ss / dim + 1e-6);
    for (var j = 0; j < dim; j++) {
      out[j] = x[j] * invRms * weight[j];
    }
  }

  function matVec(out, W, x, outDim, inDim) {
    for (var o = 0; o < outDim; o++) {
      var sum = 0.0;
      var rowOff = o * inDim;
      for (var i = 0; i < inDim; i++) {
        sum += W[rowOff + i] * x[i];
      }
      out[o] = sum;
    }
  }

  function poolNeurons(vec, len, groups) {
    var rmsVals = new Array(groups);
    var peak = 1e-6;
    for (var g = 0; g < groups; g++) {
      var start = Math.floor((g * len) / groups);
      var end = Math.floor(((g + 1) * len) / groups);
      var sq = 0.0;
      var count = Math.max(1, end - start);
      for (var i = start; i < end; i++) {
        sq += vec[i] * vec[i];
      }
      var v = Math.sqrt(sq / count + 1e-8);
      rmsVals[g] = v;
      if (v > peak) peak = v;
    }
    var res = new Array(groups);
    for (var k = 0; k < groups; k++) {
      res[k] = Number(Math.min(1.0, rmsVals[k] / peak).toFixed(4));
    }
    return res;
  }

  function BrowserMiniGPTEngine(meta, weightsArrayBuffer, dictText) {
    this.meta = meta;
    this.cfg = meta.config;
    this.tokenizer = new CharTokenizerJS(meta.tokenizer);
    this.autocorrector = new LightweightAutocorrectorJS(dictText);
    this.allowedChars = new Set(this.tokenizer.chars);

    var f32 = new Float32Array(weightsArrayBuffer);
    var slice = function (name) {
      var info = meta.tensors[name];
      return f32.subarray(info.offset, info.offset + info.length);
    };

    var C = this.cfg.n_embd;
    var T = this.cfg.block_size;
    var L = this.cfg.n_layer;
    var F = 4 * C;

    this.tokenEmb = slice("token_emb.weight");
    this.posEmb = slice("pos_emb.weight");
    this.normF = slice("norm_f.weight");

    this.blocks = [];
    this.kCache = [];
    this.vCache = [];
    for (var l = 0; l < L; l++) {
      var p = "blocks." + l;
      this.blocks.push({
        norm1: slice(p + ".norm1.weight"),
        Wq: slice(p + ".attn.q_proj.weight"),
        Wk: slice(p + ".attn.k_proj.weight"),
        Wv: slice(p + ".attn.v_proj.weight"),
        Wo: slice(p + ".attn.out_proj.weight"),
        norm2: slice(p + ".norm2.weight"),
        fcIn: slice(p + ".ffn.fc_in.weight"),
        fcOut: slice(p + ".ffn.fc_out.weight")
      });
      this.kCache.push(new Float32Array(T * C));
      this.vCache.push(new Float32Array(T * C));
    }

    // Reusable scratch vectors (zero GC pressure during token loops)
    this.x = new Float32Array(C);
    this.normBuf = new Float32Array(C);
    this.qBuf = new Float32Array(C);
    this.attBuf = new Float32Array(C);
    this.projBuf = new Float32Array(C);
    this.ffInBuf = new Float32Array(F);
    this.ffOutBuf = new Float32Array(C);
    this.logitsBuf = new Float32Array(this.cfg.vocab_size);
    this.scoresBuf = new Float32Array(T);

    // Cached token prefix currently valid in kCache/vCache
    this.cachedIds = [];
  }

  /**
   * Run 1 Transformer position `pos` (reading 0..pos from kCache/vCache).
   * Writes logits into `this.logitsBuf` and optionally returns live neural inspection stats.
   */
  BrowserMiniGPTEngine.prototype._forwardPosition = function (tokenId, pos, captureInspection) {
    var C = this.cfg.n_embd;
    var H = this.cfg.n_head;
    var HD = C / H;
    var F = 4 * C;
    var V = this.cfg.vocab_size;
    var invSqrtHD = 1.0 / Math.sqrt(HD);

    var x = this.x;
    var tOff = tokenId * C;
    var pOff = pos * C;
    for (var d = 0; d < C; d++) {
      x[d] = this.tokenEmb[tOff + d] + this.posEmb[pOff + d];
    }

    var layersInfo = null;
    var attnHeadsLast = null;
    var tailLen = Math.min(pos + 1, 16);

    if (captureInspection) {
      var embActive = 0;
      for (var ea = 0; ea < C; ea++) {
        if (Math.abs(x[ea]) > 0.02) embActive++;
      }
      layersInfo = [
        {
          name: "Embed",
          kind: "embedding",
          neurons: poolNeurons(x, C, 12),
          active_ratio: Number((embActive / C).toFixed(3))
        }
      ];
      attnHeadsLast = [];
    }

    for (var l = 0; l < this.blocks.length; l++) {
      var blk = this.blocks[l];
      var kC = this.kCache[l];
      var vC = this.vCache[l];

      rmsNorm(this.normBuf, x, blk.norm1, C);
      matVec(this.qBuf, blk.Wq, this.normBuf, C, C);
      var kvSlot = pos * C;
      matVec(kC.subarray(kvSlot, kvSlot + C), blk.Wk, this.normBuf, C, C);
      matVec(vC.subarray(kvSlot, kvSlot + C), blk.Wv, this.normBuf, C, C);

      this.attBuf.fill(0.0);
      var headPeaks = captureInspection ? [] : null;

      for (var h = 0; h < H; h++) {
        var hOff = h * HD;
        var maxScore = -Infinity;
        for (var s = 0; s <= pos; s++) {
          var kBase = s * C + hOff;
          var dot = 0.0;
          for (var hd = 0; hd < HD; hd++) {
            dot += this.qBuf[hOff + hd] * kC[kBase + hd];
          }
          var sc = dot * invSqrtHD;
          this.scoresBuf[s] = sc;
          if (sc > maxScore) maxScore = sc;
        }

        var sumExp = 0.0;
        for (var s2 = 0; s2 <= pos; s2++) {
          var e = Math.exp(this.scoresBuf[s2] - maxScore);
          this.scoresBuf[s2] = e;
          sumExp += e;
        }
        var invSum = 1.0 / Math.max(sumExp, 1e-12);
        for (var s3 = 0; s3 <= pos; s3++) {
          var w = this.scoresBuf[s3] * invSum;
          this.scoresBuf[s3] = w;
          var vBase = s3 * C + hOff;
          for (var hd2 = 0; hd2 < HD; hd2++) {
            this.attBuf[hOff + hd2] += w * vC[vBase + hd2];
          }
        }

        if (captureInspection) {
          var tailStart = pos + 1 - tailLen;
          var peakW = 0.0;
          var row = [];
          for (var ts = tailStart; ts <= pos; ts++) {
            var valW = this.scoresBuf[ts];
            if (valW > peakW) peakW = valW;
            if (l === this.blocks.length - 1) {
              row.push(Number(valW.toFixed(4)));
            }
          }
          headPeaks.push(Number(peakW.toFixed(4)));
          if (l === this.blocks.length - 1) {
            attnHeadsLast.push(row);
          }
        }
      }

      matVec(this.projBuf, blk.Wo, this.attBuf, C, C);
      for (var r1 = 0; r1 < C; r1++) x[r1] += this.projBuf[r1];

      rmsNorm(this.normBuf, x, blk.norm2, C);
      matVec(this.ffInBuf, blk.fcIn, this.normBuf, F, C);
      var ffPosCount = 0;
      for (var fIdx = 0; fIdx < F; fIdx++) {
        var gv = geluExact(this.ffInBuf[fIdx]);
        this.ffInBuf[fIdx] = gv;
        if (gv > 0.0) ffPosCount++;
      }
      matVec(this.ffOutBuf, blk.fcOut, this.ffInBuf, C, F);
      for (var r2 = 0; r2 < C; r2++) x[r2] += this.ffOutBuf[r2];

      if (captureInspection) {
        layersInfo.push({
          name: "Block " + (l + 1),
          kind: "transformer",
          neurons: poolNeurons(this.ffInBuf, F, 12),
          active_ratio: Number((ffPosCount / F).toFixed(3)),
          head_peaks: headPeaks
        });
      }
    }

    rmsNorm(this.normBuf, x, this.normF, C);
    matVec(this.logitsBuf, this.tokenEmb, this.normBuf, V, C);

    if (!captureInspection) {
      return null;
    }

    return {
      seq_len: pos + 1,
      tail_len: tailLen,
      layers: layersInfo,
      attention_heads: attnHeadsLast
    };
  };

  /**
   * Evaluate `tokenIds` (length 1..block_size) reusing the longest common KV-cache prefix.
   */
  BrowserMiniGPTEngine.prototype._evaluateSequence = function (tokenIds, captureLastInspection) {
    var cropped = tokenIds.length <= this.cfg.block_size
      ? tokenIds
      : tokenIds.slice(-this.cfg.block_size);

    var lcp = 0;
    var maxPrefix = Math.min(this.cachedIds.length, cropped.length - 1);
    while (lcp < maxPrefix && this.cachedIds[lcp] === cropped[lcp]) {
      lcp++;
    }

    var snap = null;
    for (var pos = lcp; pos < cropped.length; pos++) {
      var isLast = pos === cropped.length - 1;
      snap = this._forwardPosition(cropped[pos], pos, Boolean(captureLastInspection && isLast));
    }
    this.cachedIds = cropped.slice();
    return { cropped: cropped, snapshot: snap };
  };

  BrowserMiniGPTEngine.prototype._computeProbsAndSample = function (temperature, topK, doSample) {
    var V = this.cfg.vocab_size;
    var logits = this.logitsBuf;
    var probs = new Float32Array(V);

    if (temperature <= 0) {
      var bestId = 0;
      var bestVal = -Infinity;
      for (var z = 0; z < V; z++) {
        if (logits[z] > bestVal) {
          bestVal = logits[z];
          bestId = z;
        }
      }
      probs[bestId] = 1.0;
      return { probs: probs, sampledId: bestId };
    }

    var safeT = Math.max(0.05, temperature);
    var scaled = new Float32Array(V);
    for (var i = 0; i < V; i++) scaled[i] = logits[i] / safeT;

    if (typeof topK === "number" && topK > 0 && topK < V) {
      var sorted = Array.from(scaled).sort(function (a, b) { return b - a; });
      var thresh = sorted[topK - 1];
      for (var m = 0; m < V; m++) {
        if (scaled[m] < thresh) scaled[m] = -Infinity;
      }
    }

    var maxLogit = -Infinity;
    for (var k = 0; k < V; k++) {
      if (scaled[k] > maxLogit) maxLogit = scaled[k];
    }
    var sum = 0.0;
    for (var p = 0; p < V; p++) {
      var e = scaled[p] === -Infinity ? 0.0 : Math.exp(scaled[p] - maxLogit);
      probs[p] = e;
      sum += e;
    }
    var inv = 1.0 / Math.max(sum, 1e-12);
    for (var q = 0; q < V; q++) probs[q] *= inv;

    var sampledId = V - 1;
    if (doSample) {
      var r = Math.random();
      var cdf = 0.0;
      for (var s = 0; s < V; s++) {
        cdf += probs[s];
        if (r <= cdf) {
          sampledId = s;
          break;
        }
      }
    }
    return { probs: probs, sampledId: sampledId };
  };

  BrowserMiniGPTEngine.prototype._buildInspectionFromCurrent = function (cropped, snap, temperature, topK) {
    var V = this.cfg.vocab_size;
    var dist = this._computeProbsAndSample(temperature, topK, false);
    var probs = dist.probs;

    var activeOut = 0;
    var uniform = 1.0 / V;
    var entropy = 0.0;
    var ranked = [];
    for (var i = 0; i < V; i++) {
      var pr = probs[i];
      if (pr > uniform) activeOut++;
      if (pr > 1e-12) entropy -= pr * Math.log2(pr);
      ranked.push({
        token_id: i,
        prob: Number(pr.toFixed(5)),
        logit: Number(this.logitsBuf[i].toFixed(3)),
        token: this.tokenizer.idToToken[i],
        display: displayTokenGlyph(this.tokenizer.idToToken[i])
      });
    }
    ranked.sort(function (a, b) { return b.prob - a.prob; });

    var layers = snap.layers.slice();
    layers.push({
      name: "Output",
      kind: "head",
      neurons: poolNeurons(probs, V, 12),
      active_ratio: Number((activeOut / V).toFixed(3))
    });

    var tailIds = cropped.slice(-snap.tail_len);
    var self = this;
    var ctxTokens = tailIds.map(function (tid) {
      var ts = self.tokenizer.idToToken[tid] || "<unk>";
      return { token_id: tid, token: ts, display: displayTokenGlyph(ts) };
    });

    return {
      seq_len: snap.seq_len,
      tail_len: snap.tail_len,
      entropy_bits: Number(entropy.toFixed(3)),
      layers: layers,
      attention_heads: snap.attention_heads,
      top_predictions: ranked.slice(0, 10),
      context_tokens: ctxTokens
    };
  };

  // -------------------- PUBLIC API (MIRRORS server.py) --------------------

  BrowserMiniGPTEngine.prototype.health = function () {
    return {
      status: "ok",
      model_loaded: true,
      param_count: this.meta.param_count,
      vocab_size: this.cfg.vocab_size,
      block_size: this.cfg.block_size,
      n_layer: this.cfg.n_layer,
      n_head: this.cfg.n_head,
      n_embd: this.cfg.n_embd,
      device: "browser-f32",
      dataset: (this.meta.training_metadata && this.meta.training_metadata.dataset) || "tinyshakespeare",
      autocorrect_supported: true,
      dictionary_words: this.autocorrector.wordFreq.size,
      host: "github-pages",
      port: 0
    };
  };

  BrowserMiniGPTEngine.prototype.inspect = function (payload) {
    var rawMsg = typeof payload.message === "string" ? payload.message : "";
    var temp = Math.max(0.1, Math.min(2.0, Number(payload.temperature) || 0.8));
    var topK = Math.max(0, Math.min(this.cfg.vocab_size, Number(payload.top_k) || 40));
    var applySpaceAc = payload.apply_space_autocorrect === true;

    var promptText = rawMsg.length > MAX_PROMPT_CHARS ? rawMsg.slice(-MAX_PROMPT_CHARS) : rawMsg;
    var wordCheck = null;
    var rewrittenMessage = null;
    var suggestedRewrite = null;

    if (/[ \n\t]$/.test(promptText)) {
      var res = this.autocorrector.correctLastWordAfterSpace(promptText, this.allowedChars);
      if (res.event) {
        wordCheck = res.event;
        if (res.event.changed) {
          if (applySpaceAc) {
            promptText = res.text;
            rewrittenMessage = res.text;
          } else {
            suggestedRewrite = res.text;
          }
        }
      }
    }

    var tokenIds;
    var unkCount = 0;
    if (promptText === "") {
      tokenIds = [this.tokenizer.bosId];
    } else {
      unkCount = this.tokenizer.countUnknowns(promptText);
      tokenIds = this.tokenizer.encode(promptText);
      if (tokenIds.length === 0) tokenIds = [this.tokenizer.bosId];
    }

    var t0 = performance.now();
    var ev = this._evaluateSequence(tokenIds, true);
    var state = this._buildInspectionFromCurrent(ev.cropped, ev.snapshot, temp, topK);
    state.latency_ms = Number((performance.now() - t0).toFixed(2));
    state.unknown_char_count = unkCount;
    if (wordCheck) state.word_check = wordCheck;
    if (rewrittenMessage !== null) state.rewritten_message = rewrittenMessage;
    if (suggestedRewrite !== null) state.suggested_rewrite = suggestedRewrite;
    return state;
  };

  BrowserMiniGPTEngine.prototype.chat = function (payload) {
    var rawMsg = typeof payload.message === "string" ? payload.message : "";
    var temp = Math.max(0.1, Math.min(2.0, Number(payload.temperature) || 0.8));
    var topK = Math.max(0, Math.min(this.cfg.vocab_size, Number(payload.top_k) || 40));
    var maxNew = Math.max(1, Math.min(256, parseInt(payload.max_new_tokens, 10) || 120));
    var acEnabled = payload.autocorrect !== false;
    var includeInsp = payload.include_inspection === true;

    var warnings = [];
    var truncated = rawMsg.length > MAX_PROMPT_CHARS;
    var promptText = truncated ? rawMsg.slice(-MAX_PROMPT_CHARS) : rawMsg;
    if (truncated) warnings.push("prompt_truncated");

    var promptIds;
    var unkCount = 0;
    if (promptText.trim() === "") {
      promptIds = [this.tokenizer.bosId];
      warnings.push("whitespace_only_fallback");
    } else {
      unkCount = this.tokenizer.countUnknowns(promptText);
      if (unkCount > 0) warnings.push("out_of_distribution_chars");
      promptIds = this.tokenizer.encode(promptText);
      if (promptIds.length === 0) promptIds = [this.tokenizer.bosId];
    }

    var contextIds = promptIds.slice(-this.cfg.block_size);
    var promptLen = contextIds.length;
    var generatedIds = [];
    var corrections = [];

    var maxSteps = maxNew * 2 + 16;
    var stepIdx = 0;
    var t0 = performance.now();

    while (generatedIds.length < maxNew && stepIdx < maxSteps) {
      stepIdx++;
      var fullCtx = contextIds.concat(generatedIds).slice(-this.cfg.block_size);
      this._evaluateSequence(fullCtx, false);
      var sampled = this._computeProbsAndSample(temp, topK, true).sampledId;
      generatedIds.push(sampled);

      var sampledStr = this.tokenizer.idToToken[sampled] || "";
      if (
        acEnabled &&
        (sampledStr === " " || sampledStr === "\n" || sampledStr === "\t") &&
        maxSteps - stepIdx > maxNew - generatedIds.length
      ) {
        var genText = this.tokenizer.decode(generatedIds, true);
        var check = this.autocorrector.correctLastWordAfterSpace(
          genText,
          this.allowedChars,
          maxNew
        );
        if (check.event && check.event.changed) {
          var rewrittenIds = this.tokenizer.encode(check.text);
          if (rewrittenIds.length > 0 && rewrittenIds.length <= maxNew) {
            generatedIds = rewrittenIds;
            corrections.push({
              step: stepIdx,
              original: check.event.original_token,
              corrected: check.event.corrected_token,
              original_word: check.event.original_word,
              corrected_word: check.event.corrected_word,
              edit_distance: check.event.edit_distance,
              delimiter: sampledStr
            });
          }
        }
      }
    }

    generatedIds = generatedIds.slice(0, maxNew);
    var elapsedSec = Math.max((performance.now() - t0) / 1000.0, 1e-6);
    var fullIds = contextIds.concat(generatedIds);
    var traceFrames = [];

    if (includeInsp && fullIds.length > 0) {
      var numFrames = Math.min(6, Math.max(1, generatedIds.length));
      for (var fIdx = 0; fIdx < numFrames; fIdx++) {
        var endPos =
          promptLen +
          Math.round((fIdx / Math.max(1, numFrames - 1)) * Math.max(0, generatedIds.length - 1));
        var prefixSlice = fullIds.slice(0, Math.max(1, endPos));
        var ev = this._evaluateSequence(prefixSlice, true);
        var frame = this._buildInspectionFromCurrent(ev.cropped, ev.snapshot, temp, topK);
        if (endPos < fullIds.length) {
          frame.chosen_token = displayTokenGlyph(
            this.tokenizer.idToToken[fullIds[endPos]] || "<unk>"
          );
        }
        traceFrames.push(frame);
      }
    }

    return {
      reply: this.tokenizer.decode(generatedIds, true),
      prompt_tokens: promptLen,
      generated_tokens: generatedIds.length,
      unknown_char_count: unkCount,
      truncated: truncated,
      warnings: warnings,
      tokens_per_sec: Number((generatedIds.length / elapsedSec).toFixed(1)),
      autocorrect_enabled: acEnabled,
      autocorrect_count: corrections.length,
      autocorrections: corrections,
      trace_frames: traceFrames
    };
  };

  BrowserMiniGPTEngine.loadFromAssets = async function (basePath) {
    var prefix = basePath || ".";
    var results = await Promise.all([
      fetch(prefix + "/model_meta.json").then(function (r) {
        if (!r.ok) throw new Error("Failed to load model_meta.json (" + r.status + ")");
        return r.json();
      }),
      fetch(prefix + "/model_weights.f32.bin").then(function (r) {
        if (!r.ok) throw new Error("Failed to load model_weights.f32.bin (" + r.status + ")");
        return r.arrayBuffer();
      }),
      fetch(prefix + "/english_dictionary.txt").then(function (r) {
        if (!r.ok) throw new Error("Failed to load english_dictionary.txt (" + r.status + ")");
        return r.text();
      })
    ]);
    return new BrowserMiniGPTEngine(results[0], results[1], results[2]);
  };

  global.BrowserMiniGPTEngine = BrowserMiniGPTEngine;
})(typeof window !== "undefined" ? window : globalThis);
