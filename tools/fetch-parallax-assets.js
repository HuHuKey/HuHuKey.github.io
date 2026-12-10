#!/usr/bin/env node
"use strict";

const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");

const REPO_ROOT = path.resolve(__dirname, "..");
const TARGET_DIR = path.join(REPO_ROOT, "source", "img", "parallax");
const REQUIRED_FILES = [
  "fast_sky.webp",
  "fast_clouds.webp",
  "fast_farmt.webp",
  "fast_cliff.webp",
  "fast_ridge.webp",
  "fast_boy_shadow.webp",
  "fast_boy_lit.webp",
  "fast_near_top.webp",
  "fast_near_bot.webp",
  "leaf_far.png",
  "leaf_near.png"
];
const ASSET_ZIP_URL =
  "https://drive.google.com/uc?export=download&id=1l-H-voEKpJNHRUEJFz9H940h643cqQDY";

async function main() {
  const allPresent = REQUIRED_FILES.every((f) =>
    fs.existsSync(path.join(TARGET_DIR, f))
  );
  if (allPresent) {
    console.log("[parallax-assets] All 11 tight-cropped assets present, skipping download.");
    return;
  }

  console.log("[parallax-assets] Fetching 60fps tight-cropped parallax assets bundle...");
  const res = await fetch(ASSET_ZIP_URL, { redirect: "follow" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} ${res.statusText}`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  const tmpZip = path.join(os.tmpdir(), "hk-parallax-fast-assets.zip");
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
  console.log("[parallax-assets] Ready: all 11 fast assets extracted to source/img/parallax/.");
}

main().catch((err) => {
  console.warn("[parallax-assets] Warning (falling back to default cover):", err.message);
});
