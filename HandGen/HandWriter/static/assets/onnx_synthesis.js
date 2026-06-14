/*
 * onnx_synthesis.js -- in-browser handwriting SYNTHESIS (text -> pen strokes).
 *
 * Runs a pretrained Alex Graves synthesis network entirely in the browser via
 * onnxruntime-web. No server or Python is needed for inference -- the model runs
 * client-side, so the host only has to serve static files.
 *
 * The ONNX model (synthesis_network_52.onnx) and the inference recipe below are
 * adapted from the MIT-licensed pytorch-handwriting-synthesis-toolkit by
 * Evgenii Dolotov (https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit).
 * The only change from the original is replacing the `multivariate-normal`
 * dependency with a tiny built-in bivariate sampler (Cholesky / Box-Muller).
 *
 * Exposes:  window.generateHandwritingLine(text, bias, onProgress)
 *           -> Promise<[{x, y, eos}, ...]>   absolute, denormalised pen points
 */
(function () {
  "use strict";

  // onnxruntime-web is loaded globally as `ort` (CDN script in the page).
  if (window.ort && ort.env && ort.env.wasm) {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";
    ort.env.wasm.simd = true;
    // Use multiple WASM threads when the page is cross-origin isolated
    // (COOP+COEP headers enable SharedArrayBuffer). Without it this safely
    // stays at 1 thread -- never breaks anything.
    try {
      ort.env.wasm.numThreads = (self.crossOriginIsolated && navigator.hardwareConcurrency)
        ? Math.min(4, navigator.hardwareConcurrency) : 1;
    } catch (e) { ort.env.wasm.numThreads = 1; }
  }

  // The page sets window.HW_ONNX_URL (Django uses a hashed {% static %} path);
  // the default is a relative path that works on any static host.
  var MODEL_URL = window.HW_ONNX_URL || "assets/synthesis_network_52.onnx";
  var CHARSET = " !\"#%'()+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ[abcdefghijklmnopqrstuvwxyz";
  var MU = [8.217162132263184, 0.1212363988161087, 0.0];
  var SD = [42.34926223754883, 37.07347869873047, 1.0];

  var _sessionPromise = null;
  function getSession() {
    if (!_sessionPromise) {
      // Pure WASM. WebGPU was tried but this model has ops its EP can't run, so
      // ORT split execution GPU<->CPU and copied tensors every step -> much
      // SLOWER. WASM (with multi-threading where cross-origin isolated) is faster
      // and consistent here.
      _sessionPromise = ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
    }
    return _sessionPromise;
  }

  // ---- text encoding ----
  var charToCode = {};
  for (var i = 0; i < CHARSET.length; i++) charToCode[CHARSET[i]] = i + 1;
  var CHARSET_SIZE = CHARSET.length + 1;

  function prepareString(s) {
    var arr = [];
    for (var i = 0; i < s.length; i++) {
      var code = charToCode.hasOwnProperty(s[i]) ? charToCode[s[i]] : 0;
      for (var j = 0; j < CHARSET_SIZE; j++) arr.push(j === code ? 1 : 0);
    }
    return new ort.Tensor("float32", new Float32Array(arr), [1, s.length, CHARSET_SIZE]);
  }

  // ---- sampling helpers (replace the multivariate-normal dependency) ----
  function gaussRandom() {            // Box-Muller standard normal
    var u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function sampleBivariate(mu1, mu2, sd1, sd2, ro) {  // via Cholesky factor
    var z1 = gaussRandom(), z2 = gaussRandom();
    return {
      x: mu1 + sd1 * z1,
      y: mu2 + sd2 * (ro * z1 + Math.sqrt(Math.max(0, 1 - ro * ro)) * z2)
    };
  }
  function randomChoice(probs) {       // categorical over mixture weights
    var r = Math.random(), acc = 0;
    for (var i = 0; i < probs.length; i++) { acc += probs[i]; if (r <= acc) return i; }
    return probs.length - 1;
  }
  function argmax(a) {
    var bi = 0, bv = a[0];
    for (var i = 1; i < a.length; i++) if (a[i] > bv) { bv = a[i]; bi = i; }
    return bi;
  }
  function isEndOfString(phi, u, isEos) {
    return phi[u - 1] > 0.8 || (argmax(phi) === u - 1 && isEos);
  }

  function sampleNextPoint(pi, mu, sd, ro, eos) {
    var k = randomChoice(pi);
    var n = pi.length;
    var s = sampleBivariate(mu[k], mu[n + k], sd[k], sd[n + k], ro[k]);
    return [s.x, s.y, eos[0] > 0.5 ? 1.0 : 0.0];
  }

  function zeros(n) { return new ort.Tensor("float32", new Float32Array(n), n === 3 ? [1, 1, 3] : (n === 80 ? [1, 1, 80] : [1, n])); }

  function initialFeeds(c, bias) {
    return {
      "x": new ort.Tensor("float32", new Float32Array(3), [1, 1, 3]),
      "c": c,
      "w.1": new ort.Tensor("float32", new Float32Array(80), [1, 1, 80]),
      "k.1": new ort.Tensor("float32", new Float32Array(10), [1, 10]),
      "h1.1": new ort.Tensor("float32", new Float32Array(400), [1, 400]),
      "c1.1": new ort.Tensor("float32", new Float32Array(400), [1, 400]),
      "h2.1": new ort.Tensor("float32", new Float32Array(400), [1, 400]),
      "c2.1": new ort.Tensor("float32", new Float32Array(400), [1, 400]),
      "h3.1": new ort.Tensor("float32", new Float32Array(400), [1, 400]),
      "c3.1": new ort.Tensor("float32", new Float32Array(400), [1, 400]),
      "bias": bias
    };
  }

  // ---- main: generate one line of text as absolute pen points ----
  //
  // "Sacrificial successor" trick. This model clips the LAST glyph of a sequence:
  // with nothing after it, the network never commits to finishing the final
  // letter and then lets the pen drift. So we append a throw-away successor
  // character. The real last letter is no longer last, so it is rendered in full,
  // and the model spends its clipping + drift on the sacrificial glyph instead.
  // We then cut the stroke list at the exact step the soft attention window steps
  // ONTO the sacrificial glyph -- i.e. we ask the network itself where the real
  // text ends -- so neither the sacrificial glyph nor the trailing drift is drawn.
  window.generateHandwritingLine = async function (text, biasValue, onProgress) {
    var session = await getSession();
    text = text || "";
    var realLen = text.length;
    var SACRIFICIAL = "g";                 // a confident glyph -> crisp attention step
    var full = realLen ? (text + SACRIFICIAL) : text;
    var c = prepareString(full);
    var bias = new ort.Tensor("float32", new Float32Array([biasValue || 0]), [1]);
    var feeds = initialFeeds(c, bias);

    // Step budget sized to the REAL text (~32 steps/char observed) plus headroom
    // for the sacrificial glyph + grace. Tight enough that a rare "fall-through"
    // chunk (no clean cut) can't run away, loose enough never to clip a real one.
    var maxSteps = Math.min(560, 34 * realLen + 90);
    var px = 0, py = 0;
    var pts = [];
    var u = c.dims[1];                     // total length incl. sacrificial glyph
    var cutAt = -1;                        // pts index when attention reached sacrificial
    var MAXGRACE = 30;                     // bound on how far past the cut we keep drawing
    var maxPeak = -1, lastProgressStep = 0;   // attention-peak stall tracking

    for (var i = 0; i < maxSteps; i++) {
      var r = await session.run(feeds);
      var xTemp = sampleNextPoint(r.pi.data, r.mu.data, r.sd.data, r.ro.data, r.eos.data);

      // The real text is finished once the soft attention window's PEAK character
      // (argmax of phi) steps onto the sacrificial glyph (index >= realLen), or the
      // model's own end-of-sequence heuristic fires (it keys on that last glyph).
      // We cut there and stop -- so neither the glyph nor any drift is generated.
      // If neither fires (rare: the model's attention stayed diffuse), we fall
      // through to the step budget and let the geometric drift-trim in the layout
      // clean up; the sacrificial glyph still made the real last letter complete.
      var peak = argmax(r.phi.data);
      if (peak > maxPeak) { maxPeak = peak; lastProgressStep = i; }
      // Near-end stall: the peak reached the last real character but never stepped
      // onto the sacrificial glyph, and has sat there a while -> the real text is
      // written and the pen is now drifting. Mark the cut (downstream trim cleans
      // any residual). Gated on peak>=realLen-1 so a slow START (peak idling on the
      // first chars) is never mistaken for the end.
      var stalled = (peak >= realLen - 1) && (i - lastProgressStep) > 25;
      var modelStop = (u >= 6 && isEndOfString(r.phi.data, u, xTemp[2] > 0.5));
      if (cutAt < 0 && realLen > 0 && (peak >= realLen || modelStop || stalled)) cutAt = pts.length;
      if (modelStop && cutAt < 0) break;                      // no real text / safety

      px += xTemp[0] * SD[0] + MU[0];
      py += xTemp[1] * SD[1] + MU[1];
      pts.push({ x: px, y: py, eos: xTemp[2] });

      // Once the window has stepped onto the sacrificial glyph, the pen is still
      // FINISHING the real last letter (it lags the attention). Keep drawing until
      // that letter ends in a natural pen-lift -> the last letter is captured IN
      // FULL -- then stop, before the sacrificial glyph itself is drawn. Bounded by
      // MAXGRACE so we never wander into the glyph if no lift comes.
      if (cutAt >= 0) {
        var since = pts.length - cutAt;
        if ((since >= 3 && xTemp[2] > 0.5) || since >= MAXGRACE) break;
      }

      if (onProgress && i % 10 === 0) onProgress(Math.min(99, Math.round(i / maxSteps * 100)));

      feeds = {
        "x": new ort.Tensor("float32", Float32Array.from(xTemp), [1, 1, 3]),
        "c": c,
        "w.1": new ort.Tensor("float32", r.w.data, [1, 1, 80]),
        "k.1": new ort.Tensor("float32", r.k.data, [1, 10]),
        "h1.1": new ort.Tensor("float32", r.h1.data, [1, 400]),
        "c1.1": new ort.Tensor("float32", r.c1.data, [1, 400]),
        "h2.1": new ort.Tensor("float32", r.h2.data, [1, 400]),
        "c2.1": new ort.Tensor("float32", r.c2.data, [1, 400]),
        "h3.1": new ort.Tensor("float32", r.h3.data, [1, 400]),
        "c3.1": new ort.Tensor("float32", r.c3.data, [1, 400]),
        "bias": bias
      };
    }
    if (onProgress) onProgress(100);
    return pts;
  };

  // Warm-up: preload the model + initialise WASM during page idle, so the user's
  // first click starts generating immediately instead of waiting ~20s.
  window.warmUpHandwriting = function () { try { return getSession(); } catch (e) {} };
  setTimeout(window.warmUpHandwriting, 400);
})();
