// Compiles the shaders of the folo-gpu tests with Chrome's own WGSL compiler (Tint) and lists what it refuses.
// Run it after changing a kernel that a browser uses; src/wgsl_strict.rs is the fast check that needs neither Chrome
// nor a GPU, but it only knows the mistakes we have made before.
//
//   mkdir wgsl && FOLO_GPU_TEST_WGSL_DIR=$PWD/wgsl cargo test -p folo-gpu --lib
//   node crates/folo-gpu/tests/tint.mjs wgsl [--chrome <chrome executable>]
//
// Subgroup and cooperative-matrix variants are native only and are skipped. Needs a WebGPU adapter with shader-f16.
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [dir, flag, given] = process.argv.slice(2);
const chrome = [
  flag === "--chrome" ? given : undefined,
  process.env.CHROME_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/usr/bin/google-chrome",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
].find((p) => p && existsSync(p));
if (!dir || !chrome) {
  console.error(dir ? "tint.mjs: no Chrome found, pass --chrome" : "usage: node tint.mjs <folder of .wgsl files>");
  process.exit(2);
}
const all = readdirSync(dir).filter((f) => f.endsWith(".wgsl"));
const shaders = all
  .map((name) => ({ name, code: readFileSync(join(dir, name), "utf8") }))
  .filter(({ code }) => !/\bsubgroup|wgpu_cooperative_matrix/.test(withoutComments(code)));
if (!shaders.length) {
  console.error(`tint.mjs: no portable shaders in ${dir}`);
  process.exit(2);
}

/** Comments may name subgroups in a shader that uses none. Block comments nest. */
function withoutComments(code) {
  let text = code.replace(/\/\/.*/g, "");
  for (let before; before !== text; ) {
    before = text;
    text = text.replace(/\/\*(?:(?!\/\*|\*\/)[^])*\*\//g, " ");
  }
  return text;
}

async function compileAll() {
  const post = (body) => fetch("/result", { method: "POST", body: JSON.stringify(body) });
  try {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter?.features.has("shader-f16")) throw new Error("no WebGPU adapter with shader-f16");
    const device = await adapter.requestDevice({ requiredFeatures: ["shader-f16"] });
    const refused = [];
    for (const { name, code } of await (await fetch("/shaders")).json()) {
      const { messages } = await device.createShaderModule({ code }).getCompilationInfo();
      const error = messages.find((m) => m.type === "error");
      if (error) refused.push({ name, error: error.message, line: code.split("\n")[error.lineNum - 1] });
    }
    await post({ refused });
  } catch (e) {
    await post({ failed: String(e) });
  }
}

const server = createServer((req, res) => {
  if (req.url === "/result") {
    let body = "";
    req.on("data", (c) => (body += c)).on("end", () => (res.end(), server.emit("result", JSON.parse(body))));
  } else if (req.url === "/shaders") {
    res.end(JSON.stringify(shaders));
  } else {
    res.setHeader("content-type", "text/html");
    res.end(`<script type="module">(${compileAll})()</script>`);
  }
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const scratch = process.env.FOLO_TEST_TMP || tmpdir();
mkdirSync(scratch, { recursive: true });
const profile = mkdtempSync(join(scratch, "folo-tint-"));
const url = `http://127.0.0.1:${server.address().port}/`;
const args = ["--headless=new", "--no-first-run", "--disable-extensions", `--user-data-dir=${profile}`, url];
const browser = spawn(chrome, args, { stdio: "ignore" });
const result = await new Promise((ok) => {
  server.once("result", ok);
  browser.once("error", (e) => ok({ failed: String(e) }));
  setTimeout(() => ok({ failed: "Chrome did not answer within 5 minutes" }), 300_000).unref();
});
const gone = new Promise((ok) => (browser.exitCode === null ? browser.once("exit", ok) : ok()));
browser.kill();
await gone;
server.close();
server.closeAllConnections();
rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });

if (result.failed) {
  console.error(`tint.mjs: ${result.failed}`);
  process.exit(2);
}
for (const { name, error, line } of result.refused) console.log(`${name}: ${error}\n    ${line?.trim()}`);
console.log(`Chrome refuses ${result.refused.length} of ${shaders.length} shaders (${all.length - shaders.length} native-only ones skipped)`);
process.exit(result.refused.length ? 1 : 0);
