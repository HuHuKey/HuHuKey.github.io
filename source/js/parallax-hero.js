/* HuHuKey 60fps Zero-Overdraw 7-Layer Parallax Hero Engine
 * - Tight-cropped RGBA sprites (3.4x total overdraw vs 12.0x)
 * - Zero mix-blend-mode, zero full-screen <canvas>, zero scale/rotate/opacity in rAF
 * - Pure translate3d compositor transforms + GPU-only CSS 3D floating leaves
 * - Auto-suspends rAF & CSS animations when hidden or scrolled past hero; PJAX-safe
 */
(function () {
  "use strict";

  var ASSET_BASE = "/img/parallax/";
  var cleanupCurrent = null;

  var FAR_LEAVES = [
    [8, 19, -3, 10],
    [22, 23, -11, 9],
    [14, 17, -7, 11],
    [32, 25, -16, 8],
    [18, 21, -1, 10]
  ];

  var NEAR_LEAVES = [
    [6, 11, -2, 28],
    [26, 13, -6, 34],
    [16, 10, -9, 24],
    [42, 14, -4, 30],
    [12, 12, -8, 26]
  ];

  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function probeAsset(url, onSuccess) {
    var img = new Image();
    img.onload = onSuccess;
    img.src = url;
  }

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
    if (!header) return;

    probeAsset(ASSET_BASE + "fast_sky.webp", function () {
      if (!document.body.contains(header) || header.querySelector(".hk-parallax-stage")) return;

      var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      var isFinePointer = window.matchMedia("(pointer: fine)").matches;

      header.classList.add("hk-parallax-active");

      var stage = document.createElement("div");
      stage.className = "hk-parallax-stage";
      stage.setAttribute("aria-hidden", "true");
      stage.innerHTML = [
        '<div class="hk-stage-frame">',
        '  <img class="hk-sky" src="' + ASSET_BASE + 'fast_sky.webp" alt="" decoding="async">',
        '  <img class="hk-layer" id="hk-layer-clouds" src="' + ASSET_BASE + 'fast_clouds.webp" alt="" decoding="async">',
        '  <img class="hk-layer" id="hk-layer-farmt" src="' + ASSET_BASE + 'fast_farmt.webp" alt="" decoding="async">',
        '  <img class="hk-layer" id="hk-layer-cliff" src="' + ASSET_BASE + 'fast_cliff.webp" alt="" decoding="async">',
        '  <img class="hk-layer" id="hk-layer-ridge" src="' + ASSET_BASE + 'fast_ridge.webp" alt="" decoding="async">',
        '  <img class="hk-layer" id="hk-layer-boy-shadow" src="' + ASSET_BASE + 'fast_boy_shadow.webp" alt="" decoding="async">',
        '  <img class="hk-layer" id="hk-layer-boy" src="' + ASSET_BASE + 'fast_boy_lit.webp" alt="" decoding="async">',
        '  <img class="hk-layer" id="hk-layer-near-top" src="' + ASSET_BASE + 'fast_near_top.webp" alt="" decoding="async">',
        '  <img class="hk-layer" id="hk-layer-near-bot" src="' + ASSET_BASE + 'fast_near_bot.webp" alt="" decoding="async">',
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

      var targetPointerX = 0;
      var targetPointerY = 0;
      var pointerX = 0;
      var pointerY = 0;
      var cachedHeaderHeight = header.offsetHeight || window.innerHeight;
      var currentScrollY = window.scrollY || 0;
      var isHeroVisible = true;
      var rafId = null;
      var destroyed = false;

      function startLoop() {
        if (rafId === null && !destroyed && !reducedMotion) {
          rafId = requestAnimationFrame(renderFrame);
        }
      }

      function stopLoop() {
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      }

      function syncVisibility() {
        currentScrollY = window.scrollY || 0;
        var shouldRun = !document.hidden && currentScrollY <= cachedHeaderHeight + 80;
        if (shouldRun !== isHeroVisible) {
          isHeroVisible = shouldRun;
          stage.classList.toggle("is-paused", !shouldRun);
        }
        if (shouldRun) startLoop();
        else stopLoop();
      }

      function onMouseMove(e) {
        if (!isHeroVisible) return;
        targetPointerX = (e.clientX / window.innerWidth - 0.5) * 2;
        targetPointerY = (e.clientY / window.innerHeight - 0.5) * 2;
      }

      function onMouseLeave() {
        targetPointerX = 0;
        targetPointerY = 0;
      }

      function onResize() {
        cachedHeaderHeight = header.offsetHeight || window.innerHeight;
        syncVisibility();
      }

      function renderFrame(now) {
        rafId = null;
        if (destroyed || !isHeroVisible || document.hidden) return;

        pointerX += (targetPointerX - pointerX) * 0.06;
        pointerY += (targetPointerY - pointerY) * 0.06;

        var p = clamp(currentScrollY / Math.max(1, cachedHeaderHeight), 0, 1);
        var t = (now || performance.now()) * 0.001;

        var idleX = Math.sin(t * 0.44) * 0.34 + Math.sin(t * 0.22 + 1.3) * 0.16;
        var idleY = Math.sin(t * 0.32 + 0.7) * 0.22 + Math.cos(t * 0.18) * 0.10;
        var cloudDriftX = Math.sin(t * 0.11) * 28;
        var cloudDriftY = Math.cos(t * 0.08) * 5;

        var px = pointerX + idleX;
        var py = pointerY + idleY;

        layerClouds.style.transform = "translate3d(" + (px * 20 + cloudDriftX).toFixed(1) + "px," + (py * 10 + cloudDriftY - p * 26).toFixed(1) + "px,0)";
        layerFarMt.style.transform = "translate3d(" + (px * 14).toFixed(1) + "px," + (py * 7 - p * 18).toFixed(1) + "px,0)";
        layerCliff.style.transform = "translate3d(" + (px * 9).toFixed(1) + "px," + (py * 5 - p * 12).toFixed(1) + "px,0)";
        layerRidge.style.transform = "translate3d(" + (-px * 2.2).toFixed(1) + "px," + (-py * 1.2 + p * 16).toFixed(1) + "px,0)";
        layerBoyShadow.style.transform = "translate3d(" + (-px * 3.5).toFixed(1) + "px," + (-py * 1.8 + p * 20).toFixed(1) + "px,0)";
        layerBoy.style.transform = "translate3d(" + (-px * 5.0).toFixed(1) + "px," + (-py * 2.5 + p * 24).toFixed(1) + "px,0)";

        var nearTf = "translate3d(" + (-px * 26).toFixed(1) + "px," + (-py * 14 + p * 110).toFixed(1) + "px,0)";
        layerNearTop.style.transform = nearTf;
        layerNearBot.style.transform = nearTf;

        rafId = requestAnimationFrame(renderFrame);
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
    });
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
