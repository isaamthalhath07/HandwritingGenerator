
window.onload = function(){
    var sliderforfont = document.getElementById("fontsize");
    var FontSize = sliderforfont.value;
    sliderforfont.onchange = function(){
        FontSize = sliderforfont.value;

        $("#comment").css({"font-size":FontSize+"px"});
    }
    var sliderforskew = document.getElementById("SkewText");
    var skewDegree = sliderforskew.value;
    sliderforskew.onchange = function(){
        skewDegree = sliderforskew.value;



    }

    function addFontFromFile(fileObj) {
  const reader = new FileReader();
  reader.onload = (e) => {
    const newFont = new FontFace('temp-font', e.target.result);
    newFont.load().then((loadedFace) => {
      document.fonts.add(loadedFace);

      document.getElementById("comment").style.fontFamily = 'temp-font';
    });
  };
  reader.readAsArrayBuffer(fileObj);
}
var uploadbutton = document.getElementById('AddFont');
    uploadbutton.onchange = function(){

    var addedFont = $('#AddFont').prop('files')[0];

    if (addedFont){
        addFontFromFile(addedFont);
        }}


    var submit = document.getElementById('submitbutton');
    submit.onclick = function() {

    var font = document.getElementById("comment").style.fontFamily;
    font = font.split(", ")[0];
    var canvas = document.getElementById('myCanvas');
    var ctx = canvas.getContext('2d');
    ctx.canvas.width = 660;
    ctx.canvas.height = 940;
    var useAI = !!(document.getElementById('UseAI') && document.getElementById('UseAI').checked);












    var noOfLines = 40;
    var margin = 0.13;
    var lineHeight = 0.04;
    var topMargin = lineHeight * 2;
    var grd = ctx.createRadialGradient(0, 0, 1000, canvas.width,canvas.height, 10);
    grd.addColorStop(0, "rgba(217, 222, 219)");
    grd.addColorStop(1, "rgba(217, 222, 219)");
    ctx.fillStyle = grd;
    ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.lineWidth = 1;
    ctx.beginPath();
        var text = document.getElementById("comment").value;
        text = text.replace(/\r/g, "").split(/\n/);
        for (i = 0; i < text.length; i++) {
            if (ctx.measureText(text[i]).width * 1.5 > (canvas.width - (margin * canvas.width))) {
                // TODO: wrap long lines onto the next ruled line
            }
        }

    ctx.stroke();
    var lastY;
    for (i = 0; i <= noOfLines; i++) {
        if(i == 0){
            ctx.beginPath();
            ctx.strokeStyle='#c72222';
            ctx.moveTo(0, (topMargin * canvas.height));
            ctx.lineTo(canvas.width, (topMargin * canvas.height));
            ctx.moveTo(0, (topMargin * canvas.height)+4);
            ctx.lineTo(canvas.width, (topMargin * canvas.height)+4);
            lastY = (topMargin * canvas.height);
            ctx.stroke();
        }
        ctx.beginPath();
        ctx.strokeStyle='#212121';
        ctx.moveTo(0, lastY + (lineHeight * canvas.height));
        ctx.lineTo(canvas.width, lastY + (lineHeight * canvas.height));
        ctx.fillStyle = "rgb(16 ,45 ,102)";



        ctx.font = FontSize+ "px " + font;


        lastY = lastY + (lineHeight * canvas.height)
        if(text[i] != null && !useAI){


        ctx.fillText(text[i], margin*canvas.width, lastY);

        }

        var w = ctx.measureText(text[i]).width;


        ctx.stroke();


    }

    ctx.strokeStyle='#c72222';
    ctx.moveTo(margin * canvas.width, 0);
    ctx.lineTo(margin * canvas.width,canvas.height)
    ctx.moveTo(margin * canvas.width - 4, 0);
    ctx.lineTo(margin * canvas.width - 4,canvas.height)
    ctx.stroke();
    ctx.beginPath();
    ctx.strokeStyle='#c72222';
    ctx.fillStyle = "#c72222";
    ctx.font = "20px Arial";
    ctx.fillText("Date:___/___/___", canvas.width - 200, (topMargin * canvas.height)/2);

    if (useAI) {
        drawWithAI(ctx, canvas, margin);
    }

    }

// --- progress shown OUTSIDE the canvas, so it never marks the paper ---
function setAiStatus(msg) {
    var el = document.getElementById('aiStatus');
    if (!el) {
        el = document.createElement('div');
        el.id = 'aiStatus';
        el.style.cssText = 'position:fixed;bottom:24px;left:50%;transform:translateX(-50%);' +
            'z-index:9999;background:rgba(11,61,92,0.95);color:#e1fdff;' +
            'padding:10px 20px;border-radius:9999px;font:600 14px Arial,sans-serif;' +
            'box-shadow:0 6px 22px rgba(0,0,0,0.5);border:1px solid rgba(0,219,231,0.5);' +
            'pointer-events:none;';
        document.body.appendChild(el);
    }
    el.textContent = msg;
    el.style.display = 'block';
}
function clearAiStatus() {
    var el = document.getElementById('aiStatus');
    if (el) el.style.display = 'none';
}

// q-th percentile (0..1) of a numeric array.
function percentile(arr, q) {
    var a = arr.slice().sort(function (x, y) { return x - y; });
    var i = Math.min(a.length - 1, Math.max(0, Math.round(q * (a.length - 1))));
    return a[i];
}

// Use-AI mode: write the user's text in real handwriting. Preferred path runs the
// pretrained Graves synthesis model IN THE BROWSER (window.generateHandwritingLine);
// falls back to the server /api/generate endpoint if it isn't loaded.
function drawWithAI(ctx, canvas, margin) {
    var text = (document.getElementById('comment').value || '').replace(/\r/g, '');
    var biasEl = document.getElementById('Bias');
    var biasSlider = biasEl ? parseFloat(biasEl.value) : 5;   // UI slider 1..10
    var bias = Math.max(0, (biasSlider - 1) / 3);             // -> model bias 0..3

    if (typeof window.generateHandwritingLine === 'function') {
        drawWithOnnx(ctx, canvas, margin, text, bias);
    } else {
        drawWithServer(ctx, canvas, margin, text, bias);
    }
}

// Split text into short, individually-legible chunks (a few words each).
// Returns chunk strings plus the marker '\n' for explicit line breaks.
function chunkText(text, maxChars) {
    var out = [];
    var paras = text.split('\n');
    for (var p = 0; p < paras.length; p++) {
        if (p > 0) out.push('\n');
        var words = paras[p].split(/\s+/).filter(Boolean);
        var cur = '';
        for (var w = 0; w < words.length; w++) {
            var wd = words[w];
            if (cur && (cur + ' ' + wd).length > maxChars) { out.push(cur); cur = wd; }
            else { cur = cur ? (cur + ' ' + wd) : wd; }
        }
        if (cur) out.push(cur);
    }
    return out;
}

// Remove the trailing "drift" tail. After finishing a word the model often lifts
// the pen and then wanders (pen DOWN, attention diffuse) for many steps -- this
// draws as a slanting line AND, because it can be a large fraction of the points,
// it pollutes the percentiles used for sizing/baseline. We drop a long trailing
// pen-down run (after the last pen-lift); short trailing strokes -- real final
// letters / descenders -- are kept. A secondary far-right cutoff catches drift
// that happens to lift the pen partway through.
function trimDriftTail(pts) {
    if (!pts || pts.length < 4) return pts || [];
    var ys0 = pts.map(function (p) { return p.y; });
    var coreH = Math.max(1, percentile(ys0, 0.90) - percentile(ys0, 0.10));
    var lastLift = -1;
    for (var j = pts.length - 1; j >= 0; j--) { if (pts[j].eos > 0.5) { lastLift = j; break; } }
    // Inspect the trailing pen-down run after the last pen-lift and drop it if it
    // is drift. Two drift signatures, both requiring travel AWAY from the body so
    // a compact final letter/flourish is always kept:
    //   - a LONG run (the pen wanders for many steps), or
    //   - a STRAIGHT run (net travel ~= path length) -- the tell-tale "/" slant,
    //     which a real curvy letter never is.
    if (lastLift >= 2 && lastLift < pts.length - 2) {
        var tail = pts.slice(lastLift + 1);
        var dx = tail[tail.length - 1].x - tail[0].x, dy = tail[tail.length - 1].y - tail[0].y;
        var net = Math.sqrt(dx * dx + dy * dy), path = 0;
        for (var m = 1; m < tail.length; m++) {
            var ax = tail[m].x - tail[m - 1].x, ay = tail[m].y - tail[m - 1].y;
            path += Math.sqrt(ax * ax + ay * ay);
        }
        var straightness = path > 0 ? net / path : 0;
        var longRun = tail.length > 22 && net > 0.5 * coreH;
        var straightSlant = straightness > 0.55 && net > 0.35 * coreH;
        if (longRun || straightSlant) pts = pts.slice(0, lastLift + 1);
    }
    var xs = pts.map(function (p) { return p.x; });
    var xLo = percentile(xs, 0.02), xHi = percentile(xs, 0.98);
    var cutoff = xHi + (xHi - xLo) * 0.18;
    var nDraw = pts.length;
    for (var k = pts.length - 1; k >= 2; k--) { if (pts[k].x <= cutoff) { nDraw = k + 1; break; } }
    return pts.slice(0, nDraw);
}

// Generate one chunk, retrying once if the model "collapses" into a scribble
// (the pen barely advances horizontally -- far too narrow for the character
// count). The retry is gated to SHORT chunks: those are the ones that collapse,
// and they are cheap to regenerate -- so we never risk doubling the cost of a
// long chunk. Returns the wider (more plausible) attempt, already de-drifted.
async function generateChunk(text, bias) {
    var best = trimDriftTail(await window.generateHandwritingLine(text, bias));
    var nChars = Math.max(1, text.replace(/\s/g, '').length);
    function widthPerChar(pts) {
        if (!pts || pts.length < 2) return 0;
        var xs = pts.map(function (p) { return p.x; });
        return (percentile(xs, 0.98) - percentile(xs, 0.02)) / nChars;
    }
    if (nChars <= 7 && widthPerChar(best) < 45) {  // typical is ~100-120 units/char
        var retry = trimDriftTail(await window.generateHandwritingLine(text, bias));
        if (widthPerChar(retry) > widthPerChar(best)) best = retry;
    }
    return best;
}

// In-browser ONNX synthesis. The model loses legibility over long lines, so we
// generate SHORT chunks (a few words) and lay them left-to-right at a CONSISTENT
// scale -- filling each notebook line and wrapping to the next rule when full.
async function drawWithOnnx(ctx, canvas, margin, text, bias) {
    var marginPx = margin * canvas.width;
    var lineHeight = 0.04 * canvas.height;        // notebook rule spacing
    var topMargin = 0.08 * canvas.height;         // header rule
    var firstRule = topMargin + lineHeight;       // first writable rule
    var rightEdge = canvas.width - 14;            // wrap before this x
    var SCALE_MAX = 0.3;                          // cap so flat chunks aren't huge
    var SCALE_MIN = 0.12;                         // floor so tall chunks aren't tiny
    var rowH = lineHeight * 0.55;                 // small: fits within ONE rule with a gap
    var rowStep = lineHeight;                     // a text row on EVERY rule
    var spaceW = lineHeight * 0.45;               // gap between chunks
    var lastRule = canvas.height - rowStep;
    var chunks = chunkText(text, 12);             // ~2-3 words per chunk

    ctx.strokeStyle = 'rgb(16,45,102)';
    ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round';

    var x = marginPx, ruleIdx = 0;
    try {
        for (var ci = 0; ci < chunks.length; ci++) {
            if (chunks[ci] === '\n') { ruleIdx++; x = marginPx; continue; }
            setAiStatus('✍ AI is writing… ' + (ci + 1) + ' / ' + chunks.length);
            // de-drifted points -> clean stats for sizing & baseline
            var pts = await generateChunk(chunks[ci], bias);
            if (!pts || pts.length < 2) continue;

            var xs = pts.map(function (p) { return p.x; });
            var ys = pts.map(function (p) { return p.y; });
            var xLo = percentile(xs, 0.02), xHi = percentile(xs, 0.98);
            var coreH = percentile(ys, 0.90) - percentile(ys, 0.10);
            var yBase = percentile(ys, 0.72);       // writing baseline
            // scale the CORE letter band to rowH -> consistent small size on every rule
            var scale = Math.max(SCALE_MIN, Math.min(SCALE_MAX, rowH / Math.max(1, coreH)));
            var w = (xHi - xLo) * scale;

            // wrap to the next rule if this chunk would overflow the current line
            if (x + w > rightEdge && x > marginPx) { ruleIdx++; x = marginPx; }
            var ruleY = firstRule + ruleIdx * rowStep;
            if (ruleY > lastRule) break;            // page is full

            // clamp every point into this row's band so drift can't invade other rows
            var loC = ruleY - rowStep * 0.48, hiC = ruleY + rowStep * 0.24;
            ctx.beginPath();
            var started = false;
            for (var i = 0; i < pts.length; i++) {
                var cx = x + (pts[i].x - xLo) * scale;   // no x-clamp: draw the last letter fully
                var cy = ruleY + (pts[i].y - yBase) * scale;   // baseline sits ON the rule
                if (cy < loC) cy = loC; else if (cy > hiC) cy = hiC;   // contain rows vertically only
                if (!started) { ctx.moveTo(cx, cy); started = true; }
                else ctx.lineTo(cx, cy);
                if (pts[i].eos > 0.5) { ctx.stroke(); ctx.beginPath(); started = false; }
            }
            ctx.stroke();
            x += w + spaceW;                        // advance the cursor along the line
        }
        clearAiStatus();
    } catch (err) {
        setAiStatus('AI failed: ' + err.message);
        setTimeout(clearAiStatus, 4000);
        console.error('ONNX synthesis failed:', err);
    }
}

// Fallback: ask the Django /api/generate endpoint for strokes (already pixels).
function drawWithServer(ctx, canvas, margin, text, bias) {
    var url = 'api/generate?text=' + encodeURIComponent(text) + '&bias=' + bias.toFixed(3);
    setAiStatus('✍ AI is writing your text…');
    fetch(url).then(function (r) {
        if (!r.ok) { return r.json().then(function (j) { throw new Error(j.error || ('HTTP ' + r.status)); }); }
        return r.json();
    }).then(function (data) {
        if (data.error) { throw new Error(data.error); }
        ctx.strokeStyle = 'rgb(16,45,102)';
        ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
        (data.strokes || []).forEach(function (stroke) {
            if (stroke.length < 2) return;
            ctx.beginPath();
            ctx.moveTo(stroke[0][0], stroke[0][1]);
            for (var i = 1; i < stroke.length; i++) { ctx.lineTo(stroke[i][0], stroke[i][1]); }
            ctx.stroke();
        });
        clearAiStatus();
    }).catch(function (err) {
        setAiStatus('AI mode unavailable (' + err.message + ')');
        setTimeout(clearAiStatus, 4000);
        console.error('AI generate failed:', err);
    });
}
var showrender = document.getElementById('showrender');
container = document.getElementById( 'canvass' );
document.body.appendChild( container );

var activeControls = null;
function closeRender() {
    if (activeControls) {
        activeControls.dispose();
        activeControls = null;
    }
    container.style.display = "none";
    container.innerHTML = '';
    container.style.zIndex = 0;
    var myCanvas = document.getElementById('myCanvas');
    if (myCanvas) { myCanvas.style.display = ""; }
}

showrender.onclick = function() {
container.style.display = "block";

var closeBtn = document.createElement('button');
closeBtn.id = 'closeRenderBtn';
closeBtn.textContent = 'Close';
closeBtn.className = 'ButtonStyle';
closeBtn.style.cssText = 'position:absolute; top:15px; right:15px; z-index:10; bottom:auto;';
closeBtn.onclick = closeRender;
container.appendChild(closeBtn);


var controls;
var texture = new THREE.CanvasTexture(document.getElementById('myCanvas'));
document.getElementById('myCanvas').style.display="none";
texture.needsUpdate = true;
// Single random fold-center for the Worley distance term. The earlier code
// generated 15 points but only ever read the nearest one (sorted[0]).
var foldCenter = [Math.random()*100, Math.random()*100];

var scene = new THREE.Scene();
var camera = new THREE.PerspectiveCamera(75, (window.innerWidth/8) / (window.innerHeight/8), 0.1, 1000);
var renderer = new THREE.WebGLRenderer();
renderer.setSize((window.innerWidth/1.5) , (window.innerHeight/1.5));
container.appendChild(renderer.domElement);
window.addEventListener('resize', function(){

    var width = window.innerWidth;
    var height = window.innerHeight;
    renderer.setSize(width/3 , height/3);
    camera.aspect = width/height;
    camera.updateProjectionMatrix;
})
controls = new THREE.OrbitControls( camera, renderer.domElement );
activeControls = controls;
controls.addEventListener( 'change', render );
controls.enableDamping = true;
controls.screenSpacePanning = false;
controls.minDistance = 0;
controls.maxDistance = 500;
controls.update();

camera.position.z = 5;

scene.add(new THREE.AmbientLight(0x000055));

var keyLight = new THREE.PointLight(0xffffff, 1.0);
keyLight.position.set(4, 2, 3);
scene.add(keyLight);

var pgeom = new THREE.PlaneGeometry(5, 5, 99, 99);
var plane = THREE.SceneUtils.createMultiMaterialObject(pgeom, [
    new THREE.MeshPhongMaterial({
        color: 0xe3e6e3,
        specular: 0x3e6e3,
        side: THREE.DoubleSide,
        shading: THREE.FlatShading,
        shininess: 1.5,
        map: texture
    })
]);
scene.add(plane);
plane.rotation.x = -3.14/3.5;
noise.seed(Math.random());

for (var i = 0; i < 100; i++) {
  for (var j = 0; j < 100; j++) {
    var ex = 0.5;

    var a = i - foldCenter[0];
    var b = j - foldCenter[1];
    var worley = Math.sqrt(a*a + b*b) / 500;

    var noiseVal  = noise.perlin2(i/100, j/100) / 200;
    var noiseVal2 = noise.simplex2(i/100, j/100) / 10;

    var bumps = (
        noise.simplex2(i/100, j/100) +
        noise.simplex2((i+200)/50,   j/50)   * Math.pow(ex, 1) +
        noise.simplex2((i+400)/25,   j/25)   * Math.pow(ex, 2) +
        noise.simplex2((i+600)/12.5, j/12.5) * Math.pow(ex, 3) +
        noise.simplex2((i+800)/6.25, j/6.25) * Math.pow(ex, 4)
    ) / 50;

    var noisei = worley + noiseVal + noiseVal2 + bumps;




    pgeom.vertices[i+j*100].z +=  noisei;


}
}

function render() {
	renderer.render( scene, camera );
}

pgeom.verticesNeedUpdate = true;
render();



}
document.addEventListener('keydown', function(evt) {
    evt = evt || window.event;
    var isEscape = ("key" in evt)
        ? (evt.key === "Escape" || evt.key === "Esc")
        : (evt.keyCode === 27);
    if (isEscape && container.style.display !== "none") {
        closeRender();
    }
});
};