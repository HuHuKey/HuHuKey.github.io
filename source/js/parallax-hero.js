/* HuHuKey Adaptive-FPS 3-Tier 7-Layer Parallax Hero Engine
 * - Starts at Tier 3 (Cinema) and requires 2 consecutive <40 FPS windows AFTER full page load before degrading
 * - Floor tier is Tier 1 (never kills motion to static!), keeping cloud drift + 30Hz pointer parallax
 * - Uses independent CSS `translate` so pointer parallax composes cleanly with CSS `@keyframes` idle motion
 */
(function () {
  "use strict";

  var ASSET_BASE = "/img/parallax/";
  var MIN_TARGET_FPS = 40;
  var TIER_STORAGE_KEY = "hk_parallax_tier_v2";
  var cleanupCurrent = null;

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

  function getInitialTier() {
    try {
      sessionStorage.removeItem("hk_parallax_tier_v1");
      var saved = sessionStorage.getItem(TIER_STORAGE_KEY);
      if (saved !== null) {
        var parsed = parseInt(saved, 10);
        if (parsed >= 1 && parsed <= 3) return parsed;
      }
    } catch (e) {}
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

    var currentTier = getInitialTier();
    var stage = document.createElement("div");
    stage.className = "hk-parallax-stage hk-tier-" + currentTier;
    stage.setAttribute("aria-hidden", "true");
    stage.innerHTML = [
      '<div class="hk-stage-frame">',
      '  <img class="hk-sky" src="' + ASSET_BASE + 'fast_sky.webp" alt="" decoding="async" fetchpriority="high">',
      '  <img class="hk-layer hk-idle-clouds" id="hk-layer-clouds" src="' + ASSET_BASE + 'fast_clouds.webp" alt="" decoding="async">',
      '  <img class="hk-layer hk-idle-far" id="hk-layer-farmt" src="' + ASSET_BASE + 'fast_farmt.webp" alt="" decoding="async">',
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
      nextTier = Math.max(1, Math.min(3, nextTier));
      if (nextTier === currentTier) return;
      stage.classList.remove("hk-tier-" + currentTier);
      currentTier = nextTier;
      stage.classList.add("hk-tier-" + currentTier);
      if (persist) saveTier(currentTier);
    }

    // Adaptive FPS Governor: waits until after page load + 2s warmup, requires 2 consecutive <40 FPS windows to step down
    var stableWindows = 0;
    var lowWindows = 0;

    function startFpsGovernor() {
      stopFpsGovernor();
      if (destroyed || reducedMotion || currentTier <= 1 || !isHeroVisible || document.hidden) return;

      var frames = 0;
      var winStart = performance.now();
      var lastTs = winStart;

      function sample(now) {
        monitorRafId = null;
        if (destroyed || !isHeroVisible || document.hidden || currentTier <= 1) return;

        var dt = now - lastTs;
        lastTs = now;
        if (dt > 500) {
          winStart = now;
          frames = 0;
          monitorRafId = requestAnimationFrame(sample);
          return;
        }

        frames++;
        var elapsed = now - winStart;
        if (elapsed >= 1500) {
          var fps = (frames * 1000) / elapsed;
          frames = 0;
          winStart = now;

          if (fps < MIN_TARGET_FPS) {
            lowWindows++;
            stableWindows = 0;
            if (lowWindows >= 2) {
              lowWindows = 0;
              applyTier(currentTier - 1, true);
              if (currentTier > 1) {
                warmupTimer = setTimeout(startFpsGovernor, 500);
              }
              return;
            }
          } else {
            lowWindows = 0;
            stableWindows++;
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
      if (pointerRafId === null && !destroyed && !reducedMotion && isHeroVisible && !document.hidden) {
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
        } else if (stableWindows < 3 && currentTier > 1) {
          warmupTimer = setTimeout(startFpsGovernor, 800);
        }
      }
    }

    function onMouseMove(e) {
      if (!isHeroVisible) return;
      targetX = (e.clientX / window.innerWidth - 0.5) * 2;
      targetY = (e.clientY / window.innerHeight - 0.5) * 2;
      wakePointerLoop();
    }

    function onMouseLeave() {
      targetX = 0;
      targetY = 0;
      wakePointerLoop();
    }

    function onResize() {
      cachedHeaderHeight = header.offsetHeight || window.innerHeight;
      syncVisibility();
    }

    function setTranslate(el, x, y) {
      if (!el) return;
      el.style.translate = x.toFixed(1) + "px " + y.toFixed(1) + "px";
    }

    function stepPointer(now) {
      pointerRafId = null;
      if (destroyed || !isHeroVisible || document.hidden) return;

      if (currentTier === 1 && now - lastPointerDraw < 32) {
        pointerRafId = requestAnimationFrame(stepPointer);
        return;
      }
      lastPointerDraw = now;

      curX += (targetX - curX) * 0.08;
      curY += (targetY - curY) * 0.08;

      var dx = Math.abs(targetX - curX);
      var dy = Math.abs(targetY - curY);

      setTranslate(layerClouds, curX * 20, curY * 10);
      setTranslate(layerFarMt, curX * 14, curY * 7);
      setTranslate(layerBoy, -curX * 5.0, -curY * 2.5);
      setTranslate(layerNearTop, -curX * 24, -curY * 13);
      setTranslate(layerNearBot, -curX * 24, -curY * 13);

      if (currentTier >= 2) {
        setTranslate(layerCliff, curX * 9, curY * 4.5);
        setTranslate(layerRidge, -curX * 2.2, -curY * 1.2);
        setTranslate(layerBoyShadow, -curX * 3.5, -curY * 1.8);
      }

      if (dx > 0.002 || dy > 0.002) {
        pointerRafId = requestAnimationFrame(stepPointer);
      }
    }

    if (isFinePointer && !reducedMotion) {
      window.addEventListener("mousemove", onMouseMove, { passive: true });
      window.addEventListener("mouseleave", onMouseLeave);
    }
    window.addEventListener("scroll", syncVisibility, { passive: true });
    window.addEventListener("resize", onResize, { passive: true });
    document.addEventListener("visibilitychange", syncVisibility);

    window.__HK_PARALLAX__ = {
      getTier: function () { return currentTier; },
      setTier: function (t) { stableWindows = 3; stopFpsGovernor(); applyTier(t, true); },
      resetTier: function () {
        try { sessionStorage.removeItem(TIER_STORAGE_KEY); } catch (e) {}
        stableWindows = 0;
        lowWindows = 0;
        applyTier(3, false);
        warmupTimer = setTimeout(startFpsGovernor, 800);
      }
    };

    syncVisibility();
    if (currentTier > 1 && !reducedMotion) {
      warmupTimer = setTimeout(startFpsGovernor, 2200);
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
