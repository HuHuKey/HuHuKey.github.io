/* HuHuKey Adaptive-FPS 3-Tier 7-Layer Over-the-Shoulder Sticky Parallax Hero Engine
 * - Sticky 155vh scroll-track: hero stays pinned at 100vh while wheel drives 1.70x over-the-shoulder push-in (0..55vh),
 *   fading in a soft mist veil (cloud-white in light mode, night-black in dark mode) before the rounded article drawer rises
 * - Uses ResizeObserver so cachedHeaderHeight & cachedRunway are ALWAYS exact (never stale!)
 * - Floor tier is Tier 1 (never kills motion to static!), keeping cloud drift + 30Hz pointer & 1:1 wheel dolly zoom
 * - Uses independent CSS `translate` & `scale` so pointer + wheel dolly zoom compose cleanly with CSS `@keyframes`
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
    if (!reducedMotion) {
      header.classList.add("hk-parallax-sticky-enabled");
    }

    var stickyWrap = document.createElement("div");
    stickyWrap.className = "hk-parallax-sticky";

    var currentTier = getInitialTier();
    var stage = document.createElement("div");
    stage.className = "hk-parallax-stage hk-tier-" + currentTier;
    stage.setAttribute("aria-hidden", "true");
    stage.innerHTML = [
      '<div class="hk-stage-frame" id="hk-stage-frame">',
      '  <img class="hk-sky" id="hk-layer-sky" src="' + ASSET_BASE + 'fast_sky.webp" alt="" decoding="async" fetchpriority="high">',
      '  <img class="hk-layer hk-idle-clouds" id="hk-layer-clouds" src="' + ASSET_BASE + 'fast_clouds.webp?v=2" alt="" decoding="async">',
      '  <img class="hk-layer hk-idle-far" id="hk-layer-farmt" src="' + ASSET_BASE + 'fast_farmt.webp?v=2" alt="" decoding="async">',
      '  <img class="hk-layer" id="hk-layer-cliff" src="' + ASSET_BASE + 'fast_cliff.webp" alt="" decoding="async">',
      '  <img class="hk-layer" id="hk-layer-ridge" src="' + ASSET_BASE + 'fast_ridge.webp" alt="" decoding="async">',
      '  <img class="hk-layer" id="hk-layer-boy-shadow" src="' + ASSET_BASE + 'fast_boy_shadow.webp" alt="" decoding="async">',
      '  <img class="hk-layer" id="hk-layer-boy" src="' + ASSET_BASE + 'fast_boy_lit.webp" alt="" decoding="async">',
      '  <img class="hk-layer hk-idle-near" id="hk-layer-near-top" src="' + ASSET_BASE + 'fast_near_top.webp" alt="" decoding="async">',
      '  <img class="hk-layer hk-idle-near" id="hk-layer-near-bot" src="' + ASSET_BASE + 'fast_near_bot.webp" alt="" decoding="async">',
      '  <div class="hk-dof-vignette"></div>',
      buildLeavesMarkup(reducedMotion),
      "</div>",
      '<div class="hk-dark-mask"></div>',
      '<div class="hk-veil-mist" id="hk-veil-mist"></div>'
    ].join("");

    stickyWrap.appendChild(stage);

    // Move Butterfly's title & scroll-down arrow inside the sticky 100vh viewport so they stay framed during push-in
    var siteInfo = header.querySelector("#site-info");
    var scrollDown = header.querySelector("#scroll-down");
    if (siteInfo) stickyWrap.appendChild(siteInfo);
    if (scrollDown) stickyWrap.appendChild(scrollDown);

    header.appendChild(stickyWrap);

    var layerSky = stage.querySelector("#hk-layer-sky");
    var layerClouds = stage.querySelector("#hk-layer-clouds");
    var layerFarMt = stage.querySelector("#hk-layer-farmt");
    var layerCliff = stage.querySelector("#hk-layer-cliff");
    var layerRidge = stage.querySelector("#hk-layer-ridge");
    var layerBoyShadow = stage.querySelector("#hk-layer-boy-shadow");
    var layerBoy = stage.querySelector("#hk-layer-boy");
    var layerNearTop = stage.querySelector("#hk-layer-near-top");
    var layerNearBot = stage.querySelector("#hk-layer-near-bot");
    var veilMist = stage.querySelector("#hk-veil-mist");

    var targetX = 0;
    var targetY = 0;
    var curX = 0;
    var curY = 0;
    var cachedHeaderHeight = Math.round(window.innerHeight * 1.55);
    var cachedRunway = Math.max(1, Math.round(window.innerHeight * 0.55));
    var currentScrollY = 0;
    var rawScrollY = 0;
    var scrollDirty = false;
    var isHeroVisible = true;
    var motionRafId = null;
    var monitorRafId = null;
    var warmupTimer = null;
    var lastMotionDraw = 0;
    var destroyed = false;

    function refreshMetrics() {
      var vh = window.innerHeight || 800;
      var hh = header.offsetHeight || Math.round(vh * 1.55);
      cachedHeaderHeight = hh;
      var diff = hh - vh;
      cachedRunway = diff > 40 ? diff : Math.max(1, Math.round(vh * 0.55));
    }

    refreshMetrics();
    rawScrollY = window.scrollY || 0;
    currentScrollY = Math.max(0, Math.min(rawScrollY, cachedRunway));

    var resizeObserver = null;
    if (typeof ResizeObserver !== "undefined") {
      resizeObserver = new ResizeObserver(function () {
        if (destroyed) return;
        refreshMetrics();
        syncVisibility();
      });
      resizeObserver.observe(header);
    }

    function applyTier(nextTier, persist) {
      nextTier = Math.max(1, Math.min(3, nextTier));
      if (nextTier === currentTier) return;
      stage.classList.remove("hk-tier-" + currentTier);
      currentTier = nextTier;
      stage.classList.add("hk-tier-" + currentTier);
      if (persist) saveTier(currentTier);
    }

    // Adaptive FPS Governor: waits until after page load + 2.2s warmup, requires 2 consecutive <40 FPS windows to step down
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

    function wakeMotionLoop() {
      if (motionRafId === null && !destroyed && !reducedMotion && isHeroVisible && !document.hidden) {
        motionRafId = requestAnimationFrame(stepMotion);
      }
    }

    function stopMotionLoop() {
      if (motionRafId !== null) {
        cancelAnimationFrame(motionRafId);
        motionRafId = null;
      }
    }

    function setLayer(el, x, y, s) {
      if (!el) return;
      el.style.translate = x.toFixed(1) + "px " + y.toFixed(1) + "px";
      el.style.scale = s.toFixed(4);
    }

    function renderLayers() {
      var p = currentScrollY / cachedRunway;
      var exitP = Math.max(0, Math.min(1, (rawScrollY - cachedRunway) / Math.max(1, window.innerHeight * 0.6)));

      // B-Tier Over-the-Shoulder 1.70x 3D Push-In (1:1 wheel-bound)
      setLayer(layerSky, p * 22, -p * 18, 1 + p * 0.14);
      setLayer(layerClouds, curX * 18 + p * 36, curY * 9 - p * 46, 1 + p * 0.22);
      setLayer(layerFarMt, curX * 13 + p * 42, curY * 6 - p * 24, 1 + p * 0.30);
      setLayer(layerBoy, -curX * 5.0 - p * 92, -curY * 2.5 + p * 86, 1 + p * 0.70);
      setLayer(layerNearTop, -curX * 22 - p * 180, -curY * 12 - p * 140, 1 + p * 1.40);
      setLayer(layerNearBot, -curX * 22 - p * 60, -curY * 12 + p * 320, 1 + p * 1.40);

      if (currentTier >= 2) {
        setLayer(layerCliff, curX * 8 - p * 35, curY * 4 - p * 22, 1 + p * 0.44);
        setLayer(layerRidge, -curX * 2.0 - p * 72, -curY * 1.0 + p * 82, 1 + p * 0.56);
        setLayer(layerBoyShadow, -curX * 3.0 - p * 84, -curY * 2.0 + p * 90, 1 + p * 0.62);
      } else {
        setLayer(layerCliff, -p * 35, -p * 22, 1 + p * 0.44);
        setLayer(layerRidge, -p * 72, p * 82, 1 + p * 0.56);
        setLayer(layerBoyShadow, -p * 84, p * 90, 1 + p * 0.62);
      }

      if (siteInfo) {
        setLayer(siteInfo, curX * 6, curY * 3 - p * 120, 1 + p * 0.08);
        var fade = p > 0.40 ? Math.max(0, 1 - (p - 0.40) / 0.60) : 1;
        siteInfo.style.opacity = fade.toFixed(3);
      }

      if (veilMist) {
        var mistT = Math.max(0, Math.min(1, (p - 0.68) / 0.32));
        var mistOp = Math.min(1, mistT * 0.88 + exitP * 0.12);
        veilMist.style.opacity = mistOp.toFixed(3);
      }
    }

    function syncVisibility() {
      var scrollY = window.scrollY || 0;
      var shouldRun = !document.hidden && scrollY <= cachedHeaderHeight + 24;
      if (shouldRun !== isHeroVisible) {
        isHeroVisible = shouldRun;
        stage.classList.toggle("is-paused", !shouldRun);
        if (!shouldRun) {
          stopMotionLoop();
          stopFpsGovernor();
        } else if (stableWindows < 3 && currentTier > 1) {
          warmupTimer = setTimeout(startFpsGovernor, 800);
        }
      }
      if (shouldRun && !reducedMotion) {
        var nextScroll = Math.max(0, Math.min(scrollY, cachedRunway));
        if (Math.abs(nextScroll - currentScrollY) > 0.25 || Math.abs(scrollY - rawScrollY) > 0.5) {
          rawScrollY = scrollY;
          currentScrollY = nextScroll;
          scrollDirty = true;
          wakeMotionLoop();
        }
      }
    }

    function onMouseMove(e) {
      if (!isHeroVisible) return;
      targetX = (e.clientX / window.innerWidth - 0.5) * 2;
      targetY = (e.clientY / window.innerHeight - 0.5) * 2;
      wakeMotionLoop();
    }

    function onMouseLeave() {
      targetX = 0;
      targetY = 0;
      wakeMotionLoop();
    }

    function onResize() {
      refreshMetrics();
      syncVisibility();
    }

    function stepMotion(now) {
      motionRafId = null;
      if (destroyed || !isHeroVisible || document.hidden) return;

      // Always render immediately when driven by scroll wheel; throttle pointer-only easing to 30Hz on Tier 1
      if (!scrollDirty && currentTier === 1 && now - lastMotionDraw < 32) {
        motionRafId = requestAnimationFrame(stepMotion);
        return;
      }
      lastMotionDraw = now;
      scrollDirty = false;

      curX += (targetX - curX) * 0.08;
      curY += (targetY - curY) * 0.08;

      var dx = Math.abs(targetX - curX);
      var dy = Math.abs(targetY - curY);

      renderLayers();

      if (dx > 0.002 || dy > 0.002) {
        motionRafId = requestAnimationFrame(stepMotion);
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
    if (!reducedMotion && currentScrollY > 0) {
      renderLayers();
    }
    if (currentTier > 1 && !reducedMotion) {
      warmupTimer = setTimeout(startFpsGovernor, 2200);
    }

    cleanupCurrent = function () {
      destroyed = true;
      if (resizeObserver) resizeObserver.disconnect();
      stopMotionLoop();
      stopFpsGovernor();
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseleave", onMouseLeave);
      window.removeEventListener("scroll", syncVisibility);
      window.removeEventListener("resize", onResize);
      document.removeEventListener("visibilitychange", syncVisibility);
      if (siteInfo) {
        siteInfo.style.translate = "";
        siteInfo.style.scale = "";
        siteInfo.style.opacity = "";
        header.appendChild(siteInfo);
      }
      if (scrollDown) {
        header.appendChild(scrollDown);
      }
      if (stickyWrap.parentNode) stickyWrap.parentNode.removeChild(stickyWrap);
      header.classList.remove("hk-parallax-active", "hk-parallax-sticky-enabled");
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
