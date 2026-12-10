/* HuHuKey Zero-Idle-rAF 7-Layer Parallax Hero Engine
 * - Mounts synchronously (zero flash of old banner.webp)
 * - 0 JS rAF & 0 DOM mutations when mouse is stationary (leaves 100% main thread free for all other animations)
 * - Wakes on-demand during pointer movement and auto-sleeps as soon as motion settles
 * - Pauses CSS animations when scrolling past hero or when tab is hidden; PJAX-safe
 */
(function () {
  "use strict";

  var ASSET_BASE = "/img/parallax/";
  var cleanupCurrent = null;

  var FAR_LEAVES = [
    [10, 20, -4, 10],
    [24, 24, -12, 9],
    [16, 18, -8, 11]
  ];

  var NEAR_LEAVES = [
    [8, 12, -2, 28],
    [28, 14, -7, 32],
    [18, 11, -10, 25]
  ];

  function buildLeavesMarkup(reducedMotion) {
    if (reducedMotion) return "";
    var out = [];
    var i, item;
    for (i = 0; i < FAR_LEAVES.length; i++) {
      item = FAR_LEAVES[i];
      out.push(
        '<img class="hk-leaf hk-leaf-far" src="' + ASSET_BASE + 'leaf_far.png" alt="" decoding="async" style="top:' +
          item[0] + "%;width:" + item[3] + "px;height:" + item[3] + "px;animation-duration:" +
          item[1] + "s;animation-delay:" + item[2] + 's">'
      );
    }
    for (i = 0; i < NEAR_LEAVES.length; i++) {
      item = NEAR_LEAVES[i];
      out.push(
        '<img class="hk-leaf hk-leaf-near" src="' + ASSET_BASE + 'leaf_near.png" alt="" decoding="async" style="top:' +
          item[0] + "%;width:" + item[3] + "px;height:" + item[3] + "px;animation-duration:" +
          item[1] + "s;animation-delay:" + item[2] + 's">'
      );
    }
    return out.join("");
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

    var stage = document.createElement("div");
    stage.className = "hk-parallax-stage";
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
    var rafId = null;
    var destroyed = false;

    function wakeLoop() {
      if (rafId === null && !destroyed && !reducedMotion && isHeroVisible && !document.hidden) {
        rafId = requestAnimationFrame(stepPointer);
      }
    }

    function stopLoop() {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    function syncVisibility() {
      var scrollY = window.scrollY || 0;
      var shouldRun = !document.hidden && scrollY <= cachedHeaderHeight * 0.85;
      if (shouldRun !== isHeroVisible) {
        isHeroVisible = shouldRun;
        stage.classList.toggle("is-paused", !shouldRun);
        if (!shouldRun) stopLoop();
      }
    }

    function onMouseMove(e) {
      if (!isHeroVisible) return;
      targetX = (e.clientX / window.innerWidth - 0.5) * 2;
      targetY = (e.clientY / window.innerHeight - 0.5) * 2;
      wakeLoop();
    }

    function onMouseLeave() {
      targetX = 0;
      targetY = 0;
      wakeLoop();
    }

    function onResize() {
      cachedHeaderHeight = header.offsetHeight || window.innerHeight;
      syncVisibility();
    }

    function stepPointer() {
      rafId = null;
      if (destroyed || !isHeroVisible || document.hidden) return;

      curX += (targetX - curX) * 0.08;
      curY += (targetY - curY) * 0.08;

      var dx = Math.abs(targetX - curX);
      var dy = Math.abs(targetY - curY);

      layerClouds.style.transform = "translate3d(" + (curX * 18).toFixed(1) + "px," + (curY * 9).toFixed(1) + "px,0)";
      layerFarMt.style.transform = "translate3d(" + (curX * 13).toFixed(1) + "px," + (curY * 6).toFixed(1) + "px,0)";
      layerCliff.style.transform = "translate3d(" + (curX * 8).toFixed(1) + "px," + (curY * 4).toFixed(1) + "px,0)";
      layerRidge.style.transform = "translate3d(" + (-curX * 2.0).toFixed(1) + "px," + (-curY * 1.1).toFixed(1) + "px,0)";
      layerBoyShadow.style.transform = "translate3d(" + (-curX * 3.2).toFixed(1) + "px," + (-curY * 1.6).toFixed(1) + "px,0)";
      layerBoy.style.transform = "translate3d(" + (-curX * 4.6).toFixed(1) + "px," + (-curY * 2.2).toFixed(1) + "px,0)";

      var nearTf = "translate3d(" + (-curX * 22).toFixed(1) + "px," + (-curY * 12).toFixed(1) + "px,0)";
      layerNearTop.style.transform = nearTf;
      layerNearBot.style.transform = nearTf;

      // Auto-sleep immediately once pointer motion settles (0% idle CPU/main-thread cost!)
      if (dx > 0.002 || dy > 0.002) {
        rafId = requestAnimationFrame(stepPointer);
      }
    }

    if (isFinePointer && !reducedMotion) {
      window.addEventListener("mousemove", onMouseMove, { passive: true });
      window.addEventListener("mouseleave", onMouseLeave);
    }
    window.addEventListener("scroll", syncVisibility, { passive: true });
    window.addEventListener("resize", onResize, { passive: true });
    document.addEventListener("visibilitychange", syncVisibility);

    syncVisibility();

    cleanupCurrent = function () {
      destroyed = true;
      stopLoop();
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
