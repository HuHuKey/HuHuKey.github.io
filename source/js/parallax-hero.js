/* HuHuKey Adaptive-FPS 4-Tier 7-Layer Parallax Hero Engine
 * - Starts at Tier 3 (Cinema) and monitors real frame rate via lightweight probe windows
 * - Automatically degrades 3 -> 2 -> 1 -> 0 whenever sustained FPS drops below 40 FPS
 * - Caches optimal tier in sessionStorage so PJAX/reloads stay smooth immediately
 * - Zero idle rAF once settled; releases 100% GPU layers (display: none) when scrolled past hero
 */
(function () {
  "use strict";

  var ASSET_BASE = "/img/parallax/";
  var MIN_TARGET_FPS = 40;
  var TIER_STORAGE_KEY = "hk_parallax_tier_v1";
  var cleanupCurrent = null;

  // [top%, durationSec, delaySec, sizePx, isExtraForTier3Only]
  var FAR_LEAVES = [
    [8,  19, -3,  10, false],
    [22, 23, -11,  9, false],
    [14, 17, -7,  11, false],
    [32, 25, -16,  8, true],
    [18, 21, -1,  10, true]
  ];

  var NEAR_LEAVES = [
    [6,  11, -2,  28, false],
    [26, 13, -6,  33, false],
    [16, 10, -9,  24, false],
    [40, 14, -4,  30, true],
    [12, 12, -8,  26, true]
  ];

  function buildLeavesMarkup(reducedMotion) {
    if (reducedMotion) return "";
    var out = [];
    var i, item, extraCls;
    for (i = 0; i < FAR_LEAVES.length; i++) {
      item = FAR_LEAVES[i];
      extraCls = item[4] ? " hk-leaf-extra" : "";
      out.push(
        '<img class="hk-leaf hk-leaf-far' + extraCls + '" src="' + ASSET_BASE + 'leaf_far.png" alt="" decoding="async" style="top:' +
          item[0] + "%;width:" + item[3] + "px;height:" + item[3] + "px;animation-duration:" +
          item[1] + "s;animation-delay:" + item[2] + 's">'
      );
    }
    for (i = 0; i < NEAR_LEAVES.length; i++) {
      item = NEAR_LEAVES[i];
      extraCls = item[4] ? " hk-leaf-extra" : "";
      out.push(
        '<img class="hk-leaf hk-leaf-near' + extraCls + '" src="' + ASSET_BASE + 'leaf_near.png" alt="" decoding="async" style="top:' +
          item[0] + "%;width:" + item[3] + "px;height:" + item[3] + "px;animation-duration:" +
          item[1] + "s;animation-delay:" + item[2] + 's">'
      );
    }
    return out.join("");
  }

  function getInitialTier(reducedMotion) {
    if (reducedMotion) return 0;
    try {
      var saved = sessionStorage.getItem(TIER_STORAGE_KEY);
      if (saved !== null) {
        var parsed = parseInt(saved, 10);
        if (parsed >= 0 && parsed <= 3) return parsed;
      }
    } catch (e) {}
    // Start at Cinema Tier 3 (highest visual quality) unless hardware is clearly ultra-low-end
    var cores = navigator.hardwareConcurrency || 4;
    var mem = navigator.deviceMemory || 4;
    if (cores <= 2 || mem <= 2) return 2;
    return 3;
  }

  function saveTier(t) {
    try { sessionStorage.setItem(TIER_STORAGE_KEY, String(t)); } catch (e) {}
  }

  function mountParallaxHero() {
    if (cleanupCurrent) {
      cleanupCurrent();
      cleanupCurrent = null;
    }

    var header = document.querySelector("#page-header.full_page");
    if (!header || header.querySelector(".hk-parallax-stage")) return;

    var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var isFinePointer = window.matchMedia("(pointer: fine)").matches;

    header.classList.add("hk-parallax-active");

    var currentTier = getInitialTier(reducedMotion);
    var stage = document.createElement("div");
    stage.className = "hk-parallax-stage hk-tier-" + currentTier;
    stage.setAttribute("aria-hidden", "true");
    stage.innerHTML = [
      '<div class="hk-stage-frame">',
      '  <img class="hk-sky" src="' + ASSET_BASE + 'fast_sky.webp" alt="" decoding="async" fetchpriority="high">',
      '  <img class="hk-layer hk-idle-clouds" id="hk-layer-clouds" src="' + ASSET_BASE + 'fast_clouds.webp" alt="" decoding="async">',
      '  <img class="hk-layer" id="hk-layer-farmt" src="' + ASSET_BASE + 'fast_farmt.webp" alt="" decoding="async">',
      '  <img class="hk-layer" id="hk-layer-cliff" src="' + ASSET_BASE + 'fast_cliff.webp" alt="" decoding="async">',
      '  <img class="hk-layer" id="hk-layer-ridge" src="' + ASSET_BASE + 'fast_ridge.webp" alt="" decoding="async">',
      '  <img class="hk-layer" id="hk-layer-boy-shadow" src="' + ASSET_BASE + 'fast_boy_shadow.webp" alt="" decoding="async">',
      '  <img class="hk-layer" id="hk-layer-boy" src="' + ASSET_BASE + 'fast_boy_lit.webp" alt="" decoding="async">',
      '  <img class="hk-layer hk-idle-near" id="hk-layer-near-top" src="' + ASSET_BASE + 'fast_near_top.webp" alt="" decoding="async">',
      '  <img class="hk-layer hk-idle-near" id="hk-layer-near-bot" src="' + ASSET_BASE + 'fast_near_bot.webp" alt="" decoding="async">',
      '  <div class="hk-dof-vignette"></div>',
      buildLeavesMarkup(reducedMotion),
      "</div>"
    ].join("");

    header.insertBefore(stage, header.firstChild);

    var layerClouds = stage.querySelector("#hk-layer-clouds");
    var layerFarMt = stage.querySelector("#hk-layer-farmt");
    var layerCliff = stage.querySelector("#hk-layer-cliff");
    var layerRidge = stage.querySelector("#hk-layer-ridge");
    var layerBoyShadow = stage.querySelector("#hk-layer-boy-shadow");
    var layerBoy = stage.querySelector("#hk-layer-boy");
    var layerNearTop = stage.querySelector("#hk-layer-near-top");
    var layerNearBot = stage.querySelector("#hk-layer-near-bot");

    var targetX = 0;
    var targetY = 0;
    var curX = 0;
    var curY = 0;
    var cachedHeaderHeight = header.offsetHeight || window.innerHeight;
    var isHeroVisible = true;
    var pointerRafId = null;
    var monitorRafId = null;
    var warmupTimer = null;
    var lastPointerDraw = 0;
    var destroyed = false;

    function applyTier(nextTier, persist) {
      nextTier = Math.max(0, Math.min(3, nextTier));
      if (nextTier === currentTier) return;
      stage.classList.remove("hk-tier-" + currentTier);
      currentTier = nextTier;
      stage.classList.add("hk-tier-" + currentTier);
      if (persist) saveTier(currentTier);

      if (currentTier === 0) {
        stopPointerLoop();
        // Reset inline transforms cleanly for static crisp hero
        [layerClouds, layerFarMt, layerCliff, layerRidge, layerBoyShadow, layerBoy, layerNearTop, layerNearBot].forEach(function (el) {
          if (el) el.style.transform = "";
        });
      }
    }

    // Adaptive FPS Governor: samples 1.4s windows after initial image decode; degrades if FPS < 40, then sleeps once stable!
    var stableWindows = 0;
    function startFpsGovernor() {
      stopFpsGovernor();
      if (destroyed || reducedMotion || currentTier <= 0 || !isHeroVisible || document.hidden) return;

      var frames = 0;
      var winStart = performance.now();
      var lastTs = winStart;

      function sample(now) {
        monitorRafId = null;
        if (destroyed || !isHeroVisible || document.hidden || currentTier <= 0) return;

        var dt = now - lastTs;
        lastTs = now;
        // Ignore tab-switch spikes (> 500ms)
        if (dt > 500) {
          winStart = now;
          frames = 0;
          monitorRafId = requestAnimationFrame(sample);
          return;
        }

        frames++;
        var elapsed = now - winStart;
        if (elapsed >= 1400) {
          var fps = (frames * 1000) / elapsed;
          frames = 0;
          winStart = now;

          if (fps < MIN_TARGET_FPS) {
            stableWindows = 0;
            applyTier(currentTier - 1, true);
            // Give browser 400ms to settle after downgrade before checking next window
            if (currentTier > 0) {
              warmupTimer = setTimeout(startFpsGovernor, 400);
            }
            return;
          } else {
            stableWindows++;
            // After 3 consecutive smooth windows (~4.2s >= 40 FPS), stop governor completely (0% idle CPU!)
            if (stableWindows >= 3) {
              saveTier(currentTier);
              return;
            }
          }
        }
        monitorRafId = requestAnimationFrame(sample);
      }

      monitorRafId = requestAnimationFrame(sample);
    }

    function stopFpsGovernor() {
      if (warmupTimer !== null) {
        clearTimeout(warmupTimer);
        warmupTimer = null;
      }
      if (monitorRafId !== null) {
        cancelAnimationFrame(monitorRafId);
        monitorRafId = null;
      }
    }

    function wakePointerLoop() {
      if (pointerRafId === null && !destroyed && !reducedMotion && currentTier >= 1 && isHeroVisible && !document.hidden) {
        pointerRafId = requestAnimationFrame(stepPointer);
      }
    }

    function stopPointerLoop() {
      if (pointerRafId !== null) {
        cancelAnimationFrame(pointerRafId);
        pointerRafId = null;
      }
    }

    function syncVisibility() {
      var scrollY = window.scrollY || 0;
      var shouldRun = !document.hidden && scrollY <= cachedHeaderHeight + 16;
      if (shouldRun !== isHeroVisible) {
        isHeroVisible = shouldRun;
        stage.classList.toggle("is-paused", !shouldRun);
        if (!shouldRun) {
          stopPointerLoop();
          stopFpsGovernor();
        } else if (stableWindows < 3 && currentTier > 0) {
          warmupTimer = setTimeout(startFpsGovernor, 600);
        }
      }
    }

    function onMouseMove(e) {
      if (!isHeroVisible || currentTier === 0) return;
      targetX = (e.clientX / window.innerWidth - 0.5) * 2;
      targetY = (e.clientY / window.innerHeight - 0.5) * 2;
      wakePointerLoop();
    }

    function onMouseLeave() {
      if (currentTier === 0) return;
      targetX = 0;
      targetY = 0;
      wakePointerLoop();
    }

    function onResize() {
      cachedHeaderHeight = header.offsetHeight || window.innerHeight;
      syncVisibility();
    }

    // Passive FPS guard during active pointer movement (catches interaction drops even after idle governor slept!)
    var ptrFrames = 0;
    var ptrWinStart = 0;

    function stepPointer(now) {
      pointerRafId = null;
      if (destroyed || !isHeroVisible || document.hidden || currentTier === 0) return;

      // Tier 1 throttles pointer updates to ~30Hz for ultra-low CPU
      if (currentTier === 1 && now - lastPointerDraw < 32) {
        pointerRafId = requestAnimationFrame(stepPointer);
        return;
      }
      lastPointerDraw = now;

      if (ptrWinStart === 0) ptrWinStart = now;
      ptrFrames++;
      if (now - ptrWinStart >= 1500) {
        var ptrFps = (ptrFrames * 1000) / (now - ptrWinStart);
        ptrFrames = 0;
        ptrWinStart = now;
        if (currentTier >= 2 && ptrFps < MIN_TARGET_FPS) {
          applyTier(currentTier - 1, true);
        }
      }

      curX += (targetX - curX) * 0.08;
      curY += (targetY - curY) * 0.08;

      var dx = Math.abs(targetX - curX);
      var dy = Math.abs(targetY - curY);

      layerClouds.style.transform = "translate3d(" + (curX * 18).toFixed(1) + "px," + (curY * 9).toFixed(1) + "px,0)";
      layerFarMt.style.transform = "translate3d(" + (curX * 13).toFixed(1) + "px," + (curY * 6).toFixed(1) + "px,0)";
      layerBoy.style.transform = "translate3d(" + (-curX * 4.6).toFixed(1) + "px," + (-curY * 2.2).toFixed(1) + "px,0)";

      var nearTf = "translate3d(" + (-curX * 22).toFixed(1) + "px," + (-curY * 12).toFixed(1) + "px,0)";
      layerNearTop.style.transform = nearTf;
      layerNearBot.style.transform = nearTf;

      // Secondary parallax planes active on Tier 2 & Tier 3
      if (currentTier >= 2) {
        layerCliff.style.transform = "translate3d(" + (curX * 8).toFixed(1) + "px," + (curY * 4).toFixed(1) + "px,0)";
        layerRidge.style.transform = "translate3d(" + (-curX * 2.0).toFixed(1) + "px," + (-curY * 1.1).toFixed(1) + "px,0)";
        layerBoyShadow.style.transform = "translate3d(" + (-curX * 3.2).toFixed(1) + "px," + (-curY * 1.6).toFixed(1) + "px,0)";
      }

      if (dx > 0.002 || dy > 0.002) {
        pointerRafId = requestAnimationFrame(stepPointer);
      } else {
        ptrFrames = 0;
        ptrWinStart = 0;
      }
    }

    if (isFinePointer && !reducedMotion) {
      window.addEventListener("mousemove", onMouseMove, { passive: true });
      window.addEventListener("mouseleave", onMouseLeave);
    }
    window.addEventListener("scroll", syncVisibility, { passive: true });
    window.addEventListener("resize", onResize, { passive: true });
    document.addEventListener("visibilitychange", syncVisibility);

    // Expose lightweight debug control in console
    window.__HK_PARALLAX__ = {
      getTier: function () { return currentTier; },
      setTier: function (t) { stableWindows = 3; stopFpsGovernor(); applyTier(t, true); },
      resetTier: function () {
        try { sessionStorage.removeItem(TIER_STORAGE_KEY); } catch (e) {}
        stableWindows = 0;
        applyTier(3, false);
        warmupTimer = setTimeout(startFpsGovernor, 500);
      }
    };

    syncVisibility();
    // Wait 1.0s after mount for initial WebP image decoding before starting FPS check
    if (currentTier > 0 && !reducedMotion) {
      warmupTimer = setTimeout(startFpsGovernor, 1000);
    }

    cleanupCurrent = function () {
      destroyed = true;
      stopPointerLoop();
      stopFpsGovernor();
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseleave", onMouseLeave);
      window.removeEventListener("scroll", syncVisibility);
      window.removeEventListener("resize", onResize);
      document.removeEventListener("visibilitychange", syncVisibility);
      if (stage.parentNode) stage.parentNode.removeChild(stage);
      header.classList.remove("hk-parallax-active");
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountParallaxHero);
  } else {
    mountParallaxHero();
  }
  document.addEventListener("pjax:send", function () {
    if (cleanupCurrent) {
      cleanupCurrent();
      cleanupCurrent = null;
    }
  });
  document.addEventListener("pjax:complete", mountParallaxHero);
})();
