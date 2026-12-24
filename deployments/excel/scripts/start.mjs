// npm start: the test plugin at https://localhost:3000, for Excel to load.
import { access, readFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { serve } from "./serve.mjs";

const folder = path.join(homedir(), ".office-addin-dev-certs");
const read = name => readFile(path.join(folder, name));
let certificate;
try {
  certificate = { key: await read("localhost.key"), cert: await read("localhost.crt") };
} catch {
  console.error(`Excel only loads plugins from a trusted address, and this computer has no local certificate yet.
To add one (it asks for your password):    npx office-addin-dev-certs@3.0.1 install
To remove it when testing is done:         npx office-addin-dev-certs@3.0.1 uninstall`);
  process.exit(1);
}
try {
  await access(new URL("../src/py/pyodide.mjs", import.meta.url));
} catch {
  console.error("The browser Python files are missing. Run: npm run setup");
  process.exit(1);
}
const { url } = await serve({ port: 3000, https: certificate });
console.log(`Food Optimizer (test) is running at ${url}panel.html. Press Control-C to stop.`);
