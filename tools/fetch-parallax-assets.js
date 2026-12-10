#!/usr/bin/env node
"use strict";

const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");

const REPO_ROOT = path.resolve(__dirname, "..");
const TARGET_DIR = path.join(REPO_ROOT, "source", "img", "parallax");
const REQUIRED_FILES = [
  "opt_sky.webp",
  "opt_clouds.webp",
  "opt_farmt.webp",
  "opt_cliff.webp",
  "opt_ridge_noboy.webp",
  "opt_boy_shadow.webp",
  "opt_boy_glow.webp",
  "opt_boy.webp",
  "opt_near.webp",
  "leaf_far.png",
  "leaf_near.png"
];
const ASSET_ZIP_URL =
  "https://drive.google.com/uc?export=download&id=1QzJ4kV8L9aEQ8qJMlUXGGtrS2vlCh-y7";

async function main() {
  const allPresent = REQUIRED_FILES.every((f) =>
    fs.existsSync(path.join(TARGET_DIR, f))
  );
  if (allPresent) {
    console.log("[parallax-assets] All 11 local assets present, skipping download.");
    return;
  }

  console.log("[parallax-assets] Fetching 7-layer parallax assets bundle...");
  const res = await fetch(ASSET_ZIP_URL, { redirect: "follow" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} ${res.statusText}`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  const tmpZip = path.join(os.tmpdir(), "hk-parallax-assets.zip");
  fs.writeFileSync(tmpZip, buf);

  try {
    execFileSync("unzip", ["-o", tmpZip, "-d", REPO_ROOT], { stdio: "inherit" });
  } catch {
    execFileSync("tar", ["-xf", tmpZip, "-C", REPO_ROOT], { stdio: "inherit" });
  } finally {
    fs.rmSync(tmpZip, { force: true });
  }

  const missing = REQUIRED_FILES.filter(
    (f) => !fs.existsSync(path.join(TARGET_DIR, f))
  );
  if (missing.length > 0) {
    throw new Error("Missing extracted assets: " + missing.join(", "));
  }
  console.log("[parallax-assets] Ready: all 11 assets extracted to source/img/parallax/.");
}

main().catch((err) => {
  console.warn("[parallax-assets] Warning (falling back to default cover):", err.message);
});
