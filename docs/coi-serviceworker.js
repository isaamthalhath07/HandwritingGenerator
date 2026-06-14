/*! coi-serviceworker v0.1.7 - Guido Zuidhof and contributors, MIT license
 * https://github.com/gzuidhof/coi-serviceworker
 * Adds COOP/COEP headers via a service worker so the page becomes
 * crossOriginIsolated -> SharedArrayBuffer -> multi-threaded WASM.
 * Used here to let onnxruntime-web run the handwriting model on several CPU
 * cores. Fully optional: if it doesn't engage, ONNX just stays single-threaded.
 */
let coepCredentialless = false;
if (typeof window === 'undefined') {
    self.addEventListener("install", () => self.skipWaiting());
    self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

    self.addEventListener("message", (ev) => {
        if (!ev.data) return;
        if (ev.data.type === "deregister") {
            self.registration.unregister()
                .then(() => self.clients.matchAll())
                .then((clients) => clients.forEach((client) => client.navigate(client.url)));
        } else if (ev.data.type === "coepCredentialless") {
            coepCredentialless = ev.data.value;
        }
    });

    self.addEventListener("fetch", function (event) {
        const r = event.request;
        if (r.cache === "only-if-cached" && r.mode !== "same-origin") return;

        const request = (coepCredentialless && r.mode === "no-cors")
            ? new Request(r, { credentials: "omit" })
            : r;
        event.respondWith(
            fetch(request)
                .then((response) => {
                    if (response.status === 0) return response;
                    const newHeaders = new Headers(response.headers);
                    newHeaders.set("Cross-Origin-Embedder-Policy",
                        coepCredentialless ? "credentialless" : "require-corp");
                    if (!coepCredentialless) newHeaders.set("Cross-Origin-Resource-Policy", "cross-origin");
                    newHeaders.set("Cross-Origin-Opener-Policy", "same-origin");
                    return new Response(response.body, {
                        status: response.status,
                        statusText: response.statusText,
                        headers: newHeaders,
                    });
                })
                .catch((e) => console.error(e))
        );
    });
} else {
    (() => {
        const reloadedBySelf = window.sessionStorage.getItem("coiReloadedBySelf");
        window.sessionStorage.removeItem("coiReloadedBySelf");
        const coepDegrading = (reloadedBySelf == "coepdegrade");

        const n = navigator;
        if (n.serviceWorker && n.serviceWorker.controller) {
            n.serviceWorker.controller.postMessage({ type: "coepCredentialless", value: false });
        }

        if (!window.crossOriginIsolated && !coepDegrading && n.serviceWorker) {
            n.serviceWorker.register(window.document.currentScript.src).then(
                (registration) => {
                    registration.addEventListener("updatefound", () => {
                        window.sessionStorage.setItem("coiReloadedBySelf", "updatefound");
                    });
                    if (registration.active && !n.serviceWorker.controller) {
                        window.sessionStorage.setItem("coiReloadedBySelf", "notcontrolling");
                        window.location.reload();
                    }
                },
                (err) => { console.error("COOP/COEP Service Worker failed to register:", err); }
            );
        }
    })();
}
