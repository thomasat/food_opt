// Serves src/ (or a built site) on this computer. As on GitHub Pages, no security header is sent: the page carries its own rules.
import { readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import http from "node:http";
import https from "node:https";
import path from "node:path";
import { fileURLToPath } from "node:url";

const TYPES = { ".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript",
  ".json": "application/json", ".wasm": "application/wasm", ".png": "image/png" };
const SOURCE = fileURLToPath(new URL("../src/", import.meta.url));
export const SECURITY_POLICY = /http-equiv="Content-Security-Policy" content="([^"]+)"/.exec(readFileSync(path.join(SOURCE, "panel.html"), "utf8"))?.[1];

// `speed` in bytes a second, for trying a slow connection.
const answering = (speed, ROOT) => async function answer(request, response) {
  const headers = { "Cache-Control": "no-cache" };
  try {
    const file = path.join(ROOT, decodeURIComponent(new URL(request.url, "http://localhost").pathname));
    if (!file.startsWith(ROOT)) throw new Error("outside the folder");
    const body = await readFile(file);
    response.writeHead(200, { ...headers, "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream" });
    if (speed) for (let i = 0; i < body.length; i += speed / 20) { response.write(body.subarray(i, i + speed / 20)); await new Promise(r => setTimeout(r, 50)); }
    response.end(speed ? undefined : body);
  } catch {
    response.writeHead(404, headers);
    response.end();
  }
}

export async function serve({ port = 3000, https: certificate = null, speed = 0, root = SOURCE } = {}) {
  const answer = answering(speed, root);
  const server = certificate ? https.createServer(certificate, answer) : http.createServer(answer);
  await new Promise((resolve, reject) => server.once("error", reject).listen(port, "localhost", resolve));
  return {
    url: `${certificate ? "https" : "http"}://localhost:${server.address().port}/`,
    close: () => new Promise(resolve => { server.close(resolve); server.closeAllConnections(); }),
  };
}
