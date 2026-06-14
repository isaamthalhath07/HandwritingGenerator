# HandGen

A browser-based handwriting-on-notebook-paper generator. Type text and render it onto a lined notebook page — either in a handwriting **font** of your choice, or as **AI-synthesized cursive** that draws your actual words stroke by stroke — then view the page as a 3D crumpled sheet of paper lit with Three.js.

**Live demo (static, GitHub Pages):** https://isaamthalhath07.github.io/HandGenWebServer/
**Live app (Django on Render):** https://handgen.onrender.com

---

## Interface

The UI was redesigned from the original prototype into a futuristic, mobile-responsive "handwriting studio" — a dark glassmorphism theme with neon cyan/violet accents. The redesign was generated with [Google Stitch](https://stitch.withgoogle.com) (via its MCP server) and then hand-integrated so all the original functionality kept working.

### Before → After (desktop)

| Original prototype | Redesigned (Stitch) |
|---|---|
| ![Old desktop UI](docs/screenshots/before-desktop.png) | ![New desktop UI](docs/screenshots/after-desktop.png) |

### Mobile (responsive)

The redesigned layout stacks vertically on phones; the original was a fixed desktop-only layout.

| Original on mobile | Redesigned on mobile |
|---|---|
| ![Old mobile UI](docs/screenshots/before-mobile.png) | ![New mobile UI](docs/screenshots/after-mobile.png) |

> The Stitch design concept that the integration was based on is saved at [`docs/screenshots/stitch-mockup.png`](docs/screenshots/stitch-mockup.png).

## Features

- **AI handwriting synthesis ("Use AI").** Renders your typed text as genuine, flowing cursive using a pretrained Alex Graves recurrent handwriting-synthesis network — run **entirely in your browser** via [onnxruntime-web](https://onnxruntime.ai/), so it works on the static GitHub Pages site with no server. Text is split into short chunks, each laid out along the ruled lines and wrapped to fill the page. A **Bias** slider controls neatness (higher bias = steadier, more legible strokes). Progress is shown in an off-canvas status pill so the paper itself stays clean.
- **Handwriting fonts.** Eight Google Fonts pre-loaded (Pacifico, Caveat, Architects Daughter, Cookie, Covered By Your Grace, Gochi Hand, Great Vibes, Homemade Apple).
- **Upload your own font.** Drop in a `.ttf` or `.otf` and the text re-renders in it. The font stays local to your browser — nothing is uploaded.
- **Adjustable font size and skew.** Sliders for both.
- **Notebook-paper canvas.** Red header and margin rules, evenly-spaced blue horizontal rules, gray paper background, and a "Date:___/___/___" stamp.
- **3D crumpled paper view.** Click *Render 3D* to map the 2D notebook canvas onto a 99×99 plane in Three.js, with vertex displacement from a mix of Perlin, Simplex, and Worley noise to simulate folds and wrinkles. Orbit the camera by dragging inside the 3D view; press *Close* or Esc to exit.
- **Responsive** — works on desktop and mobile.

## AI handwriting synthesis

The "Use AI" mode is a full implementation of the handwriting-**synthesis** network from Alex Graves' *Generating Sequences with Recurrent Neural Networks* — a stack of LSTMs that emits, at each timestep, a mixture-density distribution over the next pen offset (plus a pen-up probability) while a learned soft **attention window** slides monotonically along the input characters so the strokes spell out the requested text.

Two implementations live in this repo:

- **In-browser (primary).** [`docs/assets/onnx_synthesis.js`](docs/assets/onnx_synthesis.js) runs a pretrained model, `synthesis_network_52.onnx`, step-by-step via onnxruntime-web (WASM, multi-threaded when the page is cross-origin isolated). The model and inference recipe are adapted from the MIT-licensed [pytorch-handwriting-synthesis-toolkit](https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit) by Evgenii Dolotov; the only change is swapping the `multivariate-normal` dependency for a tiny built-in bivariate sampler.
- **From scratch (reference).** [`HandGen/HandWriter/handwriting_rnn/`](HandGen/HandWriter/handwriting_rnn) is a dependency-light NumPy implementation of the prediction and synthesis networks with **hand-derived backprop, numerically gradient-checked** — written to demonstrate a ground-up understanding of the paper. See its [README](HandGen/HandWriter/handwriting_rnn/README.md). It also backs the Django `/api/generate` fallback.

Layout work happens in [`CanvasScript.js`](docs/assets/CanvasScript.js): each chunk is scaled to the ruled-line height with robust (percentile-based) sizing, laid left-to-right, and wrapped. Two touches keep it legible on long text: a trailing **drift-trim** removes the stray slant the model tends to leave after a word, and a **"sacrificial successor"** trick — append a throwaway glyph, then cut the strokes at the exact step the attention window hands off to it — ensures the final letter of every chunk is drawn in full.

## Tech stack

- **Frontend:** vanilla JS, jQuery, [Tailwind CSS](https://tailwindcss.com) (via CDN) for the redesigned UI, Three.js r84, [noisejs](https://github.com/josephg/noisejs).
- **AI inference:** [onnxruntime-web](https://onnxruntime.ai/) (WASM) in the browser; a pretrained Graves synthesis model (`synthesis_network_52.onnx`). `coi-serviceworker.js` adds COOP/COEP so `SharedArrayBuffer` enables multi-threaded WASM on Pages.
- **Design:** [Google Stitch](https://stitch.withgoogle.com) generated the futuristic glassmorphism design system ("Digital Ink Synthesis").
- **Backend:** Django 3.1 (Python 3.7+) with a `/api/generate` stroke-synthesis endpoint (server-side fallback). Deployed on [Render](https://render.com) via `render.yaml` with gunicorn + WhiteNoise; `SECRET_KEY`/`DEBUG` are read from environment variables.

## How it works

1. **Text input → 2D canvas (fonts).** On *Write*, [`CanvasScript.js`](docs/assets/CanvasScript.js) fills `#myCanvas` with a gray paper background, draws the red margin/header rules and blue horizontal lines, then renders each line of input in the selected font with `ctx.fillText`.
2. **Text input → 2D canvas (AI).** With *Use AI* on, the text is chunked and each chunk is generated stroke-by-stroke by the synthesis network (mixture-density sampling + character attention), then scaled, placed on the next ruled line, and wrapped — drawing real, connected cursive instead of a font.
3. **2D canvas → 3D texture.** On *Render 3D*, the 2D canvas is wrapped in a `THREE.CanvasTexture` and applied to a `MeshPhongMaterial` on a `PlaneGeometry(5, 5, 99, 99)`.
4. **Procedural crumpling.** Each of the plane's 10 000 vertices receives a Z offset from a sum of: a Worley-style fold-distance term, low-frequency Perlin noise, mid-frequency Simplex noise, and five octaves of Simplex (Brownian) detail.
5. **Camera + lighting.** A `PerspectiveCamera`, one `AmbientLight`, one white `PointLight`, and `OrbitControls` scoped to the renderer canvas.

## Running locally

### As a static site (recommended — no Python needed)

The in-browser AI synthesis works here too. Serve the `docs/` folder (a server is needed so the WASM/model files load with correct MIME types):

```powershell
cd docs
python -m http.server 8000
# then visit http://localhost:8000/
```

> Multi-threaded WASM (and therefore the fastest AI synthesis) only engages when the page is cross-origin isolated, which happens automatically on GitHub Pages. Locally it falls back to single-threaded — still fully functional, just slower.

### As a Django app

```powershell
pip install "Django>=3.1,<3.2"
cd HandGen
python manage.py runserver
# then visit http://127.0.0.1:8000/writer/
```

> Note: the Django template (`HandGen/HandWriter/templates/HandWriter/base.html`) is the original UI. The redesigned UI currently lives in `docs/index.html`. See [Known issues](#known-issues--limitations).

## Project structure

```
.
├── docs/                              # GitHub Pages serves from here
│   ├── index.html                     # Redesigned static UI (Stitch + Tailwind)
│   ├── assets/                        # JS, CSS, Three.js, + AI synthesis:
│   │   ├── CanvasScript.js            #   2D canvas + AI layout engine
│   │   ├── onnx_synthesis.js          #   in-browser Graves synthesis (onnxruntime-web)
│   │   ├── synthesis_network_52.onnx  #   pretrained model weights
│   │   └── coi-serviceworker.js       #   COOP/COEP for multi-threaded WASM
│   └── screenshots/                   # before/after UI screenshots (used by this README)
│
├── HandGen/                           # Django source (original UI + server fallback)
│   ├── manage.py
│   ├── HandGen/                       # Django project config
│   └── HandWriter/                    # The single Django app
│       ├── views.py                   # writer view + /api/generate stroke endpoint
│       ├── templates/HandWriter/base.html
│       ├── static/assets/             # source of truth for the JS engine (mirrored to docs/)
│       ├── handwriting_rnn/           # from-scratch NumPy Graves network (gradient-checked)
│       └── synthesis/                 # vendored pretrained model for the server fallback
│
├── render.yaml                        # Render.com Blueprint (gunicorn + WhiteNoise)
├── .mcp.json                          # Stitch MCP server config (remote HTTP endpoint)
├── refresh-stitch-token.ps1           # Refreshes the hourly Stitch access token
└── README.md
```

`HandGen/HandWriter/static/assets/` is the source of truth for the JS engine; `docs/assets/` mirrors it for Pages — changes to one must be mirrored to the other.

## Known issues / limitations

- **Two UIs exist.** The redesigned UI is `docs/index.html`; the Django template still serves the original layout. They share the same JS engine. Folding the redesign back into the Django template (or dropping Django) is a future cleanup.
- **AI synthesis is best-effort.** The pretrained model occasionally renders an uncommon word as a scribble or a slightly malformed glyph; the layout retries obvious collapses and trims drift, but it isn't perfect on every word.
- **Style slider is not wired** — only the Bias slider currently affects AI output.
- **Skew slider** value is read into a JS variable but never applied to the canvas transform.
- **`SECRET_KEY` has a public dev fallback** in `HandGen/HandGen/settings.py`. Production reads `DJANGO_SECRET_KEY` from the environment (Render generates and injects one), but the committed fallback must never be used for a real deployment.

## Roadmap

- **Voronoi crease network** for sharper, more paper-like folds.
- **PNG export** of the 3D rendered view.
- **More paper presets:** graph, dotted, parchment, legal-pad yellow.
- **Wire the Skew and Style sliders** (skew → `ctx.transform`; style → a learned style/primer for the synthesis network).
- **Unify the two UIs** and migrate Three.js off r84.

## Stitch MCP setup (for redesign work)

The futuristic UI was generated through Google Stitch's MCP server. To drive Stitch yourself:

1. Have a Google Cloud project with the Stitch API enabled, and `gcloud` installed and authenticated (`gcloud auth login`).
2. `.mcp.json` points your MCP client at the official remote endpoint `https://stitch.googleapis.com/mcp` using a bearer token from the `STITCH_TOKEN` env var.
3. The token expires hourly — run `./refresh-stitch-token.ps1` to refresh it, then restart your MCP client.

No credentials are committed; the service-account key and token are gitignored / env-only.

## Contributing

Workflow:

1. Branch from `main` with a short, descriptive kebab-case name (e.g. `voronoi-crease-shader`).
2. One logical change per PR.
3. If you touch `HandGen/HandWriter/static/assets/`, mirror the change into `docs/assets/` in the same commit.

## License

Not yet specified. Until a license is added, default copyright applies — please do not redistribute without permission.
