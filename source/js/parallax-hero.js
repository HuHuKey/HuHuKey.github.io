/* HuHuKey 7-Layer Optical Depth-of-Field Parallax Hero Engine
 * - Graceful asset probe: keeps original Butterfly banner until /img/parallax/ assets are uploaded
 * - Pure GPU translate3d/scale transforms (zero runtime blur, zero per-frame layout reads)
 * - Auto-suspends rAF & tsParticles when hidden or scrolled past hero; PJAX-safe
 */
(function () {
  "use strict";

  var ASSET_BASE = "/img/parallax/";
  var TSPARTICLES_CDN = "https://cdn.jsdelivr.net/npm/tsparticles@2.12.0/tsparticles.bundle.min.js";
  var cleanupCurrent = null;

  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function loadTsParticles(cb) {
    if (window.tsParticles) {
      cb();
      return;
    }
    var existing = document.querySelector('script[data-hk-tsparticles="1"]');
    if (existing) {
      existing.addEventListener("load", cb, { once: true });
      return;
    }
    var s = document.createElement("script");
    s.src = TSPARTICLES_CDN;
    s.async = true;
    s.dataset.hkTsparticles = "1";
    s.onload = cb;
    document.head.appendChild(s);
  }

  function probeAsset(url, onSuccess) {
    var img = new Image();
    img.onload = onSuccess;
    img.src = url;
  }

  function mountParallaxHero() {
    if (cleanupCurrent) {
      cleanupCurrent();
      cleanupCurrent = null;
    }

    var header = document.querySelector("#page-header.full_page");
    if (!header) return;

    probeAsset(ASSET_BASE + "opt_sky.webp", function () {
      if (!document.body.contains(header) || header.querySelector(".hk-parallax-stage")) return;

      header.classList.add("hk-parallax-active");

      var stage = document.createElement("div");
      stage.className = "hk-parallax-stage";
      stage.setAttribute("aria-hidden", "true");
      stage.innerHTML = [
        '<div class="hk-stage-frame">',
        '  <div class="hk-layer" id="hk-layer-sky"><img src="' + ASSET_BASE + 'opt_sky.webp" alt="" decoding="async"></div>',
        '  <div class="hk-layer" id="hk-layer-clouds"><img src="' + ASSET_BASE + 'opt_clouds.webp" alt="" decoding="async"></div>',
        '  <div class="hk-layer" id="hk-layer-farmt"><img src="' + ASSET_BASE + 'opt_farmt.webp" alt="" decoding="async"></div>',
        '  <div class="hk-layer" id="hk-layer-cliff"><img src="' + ASSET_BASE + 'opt_cliff.webp" alt="" decoding="async"></div>',
        '  <div id="hk-tsparticles-far"></div>',
        '  <div class="hk-layer" id="hk-layer-ridge"><img src="' + ASSET_BASE + 'opt_ridge_noboy.webp" alt="" decoding="async"></div>',
        '  <div class="hk-layer" id="hk-layer-boy-shadow"><img src="' + ASSET_BASE + 'opt_boy_shadow.webp" alt="" decoding="async"></div>',
        '  <div class="hk-layer" id="hk-layer-boy-glow"><img src="' + ASSET_BASE + 'opt_boy_glow.webp" alt="" decoding="async"></div>',
        '  <div class="hk-layer" id="hk-layer-boy"><img src="' + ASSET_BASE + 'opt_boy.webp" alt="" decoding="async"></div>',
        '  <div class="hk-layer" id="hk-layer-near"><img src="' + ASSET_BASE + 'opt_near.webp" alt="" decoding="async"></div>',
        '  <div class="hk-dof-vignette"></div>',
        '  <div id="hk-tsparticles-near"></div>',
        '</div>'
      ].join("");

      header.insertBefore(stage, header.firstChild);

      var layerSky = stage.querySelector("#hk-layer-sky");
      var layerClouds = stage.querySelector("#hk-layer-clouds");
      var layerFarMt = stage.querySelector("#hk-layer-farmt");
      var layerCliff = stage.querySelector("#hk-layer-cliff");
      var layerRidge = stage.querySelector("#hk-layer-ridge");
      var layerBoyShadow = stage.querySelector("#hk-layer-boy-shadow");
      var layerBoyGlow = stage.querySelector("#hk-layer-boy-glow");
      var layerBoy = stage.querySelector("#hk-layer-boy");
      var layerNear = stage.querySelector("#hk-layer-near");

      var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      var isFinePointer = window.matchMedia("(pointer: fine)").matches;
      var targetPointerX = 0;
      var targetPointerY = 0;
      var pointerX = 0;
      var pointerY = 0;
      var cachedHeaderHeight = header.offsetHeight || window.innerHeight;
      var currentScrollY = window.scrollY || 0;
      var isHeroVisible = true;
      var rafId = null;
      var destroyed = false;
      var tsFar = null;
      var tsNear = null;
      var leavesPlaying = false;

      function setLeavesActive(active) {
        if (active && !leavesPlaying) {
          if (tsFar) tsFar.play();
          if (tsNear) tsNear.play();
          leavesPlaying = true;
        } else if (!active && leavesPlaying) {
          if (tsFar) tsFar.pause();
          if (tsNear) tsNear.pause();
          leavesPlaying = false;
        }
      }

      function startLoop() {
        if (rafId === null && !destroyed) {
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
        if (shouldRun) {
          if (!reducedMotion) setLeavesActive(true);
          startLoop();
        } else {
          setLeavesActive(false);
          stopLoop();
        }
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
        var k = reducedMotion ? 0 : 1.0;
        var t = (now || performance.now()) * 0.001;

        var idleX = (Math.sin(t * 0.44) * 0.34 + Math.sin(t * 0.22 + 1.3) * 0.16) * k;
        var idleY = (Math.sin(t * 0.32 + 0.7) * 0.22 + Math.cos(t * 0.18) * 0.10) * k;
        var breathe = Math.sin(t * 0.36) * 0.004 * k;
        var cloudDriftX = Math.sin(t * 0.11) * 32 * k;
        var cloudDriftY = Math.cos(t * 0.08) * 6 * k;
        var leafBreeze = Math.sin(t * 0.55 + 0.3) * 0.32 * k;

        var px = pointerX * k + idleX;
        var py = pointerY * k + idleY;

        layerSky.style.transform = "translate3d(" + (px * 8).toFixed(2) + "px," + (py * 5 - p * 14 * k).toFixed(2) + "px,0) scale(" + (1.09 + breathe * 0.6 + p * 0.06 * k).toFixed(4) + ")";
        layerClouds.style.transform = "translate3d(" + (px * 24 + cloudDriftX).toFixed(2) + "px," + (py * 12 + cloudDriftY - p * 32 * k).toFixed(2) + "px,0) scale(" + (1.10 + breathe + p * 0.10 * k).toFixed(4) + ")";
        layerFarMt.style.transform = "translate3d(" + (px * 17).toFixed(2) + "px," + (py * 9 - p * 22 * k).toFixed(2) + "px,0) scale(" + (1.09 + breathe * 0.8 + p * 0.12 * k).toFixed(4) + ")";
        layerCliff.style.transform = "translate3d(" + (px * 11).toFixed(2) + "px," + (py * 6 - p * 16 * k).toFixed(2) + "px,0) scale(" + (1.10 + breathe * 0.9 + p * 0.14 * k).toFixed(4) + ")";

        layerRidge.style.transform = "translate3d(" + (-px * 2.4).toFixed(2) + "px," + (-py * 1.4 + p * 20 * k).toFixed(2) + "px,0) scale(" + (1.08 + breathe * 0.22 + p * 0.07 * k).toFixed(4) + ")";
        layerBoyShadow.style.transform = "translate3d(" + (-px * 3.8).toFixed(2) + "px," + (-py * 2.1 + p * 24 * k).toFixed(2) + "px,0) scale(" + (1.081 + breathe * 0.30 + p * 0.085 * k).toFixed(4) + ")";

        var boyTf = "translate3d(" + (-px * 5.2).toFixed(2) + "px," + (-py * 2.8 + p * 28 * k).toFixed(2) + "px,0) scale(" + (1.084 + breathe * 0.42 + p * 0.105 * k).toFixed(4) + ")";
        layerBoy.style.transform = boyTf;
        layerBoyGlow.style.transform = boyTf;
        layerBoyGlow.style.opacity = (0.80 + Math.sin(t * 0.85) * 0.16).toFixed(3);

        layerNear.style.transform = "translate3d(" + (-px * 32).toFixed(2) + "px," + (-py * 18 + p * 140 * k).toFixed(2) + "px,0) scale(" + (1.11 + breathe * 1.6 + p * 0.22 * k).toFixed(4) + ") rotate(" + leafBreeze.toFixed(3) + "deg)";

        rafId = requestAnimationFrame(renderFrame);
      }

      if (isFinePointer && !reducedMotion) {
        window.addEventListener("mousemove", onMouseMove, { passive: true });
        window.addEventListener("mouseleave", onMouseLeave);
      }
      window.addEventListener("scroll", syncVisibility, { passive: true });
      window.addEventListener("resize", onResize, { passive: true });
      document.addEventListener("visibilitychange", syncVisibility);

      if (!reducedMotion) {
        loadTsParticles(function () {
          if (destroyed || !window.tsParticles) return;
          window.tsParticles.load("hk-tsparticles-far", {
            fullScreen: { enable: false },
            fpsLimit: 30,
            detectRetina: false,
            particles: {
              number: { value: 9, density: { enable: true, area: 1450 } },
              shape: { type: "image", image: { src: ASSET_BASE + "leaf_far.png", width: 64, height: 64 } },
              opacity: { value: { min: 0.48, max: 0.82 } },
              size: { value: { min: 5, max: 10 } },
              move: { enable: true, direction: "bottom-right", speed: { min: 0.35, max: 0.82 }, straight: false, outModes: { default: "out" } },
              wobble: { enable: true, distance: 10, speed: { min: 2, max: 4.5 } },
              tilt: { enable: true, direction: "random", value: { min: 0, max: 360 }, animation: { enable: true, speed: 7 } },
              roll: { enable: true, darken: { enable: true, value: 14 }, speed: { min: 3, max: 6 } },
              rotate: { value: { min: 0, max: 360 }, direction: "random", animation: { enable: true, speed: 5 } }
            }
          }).then(function (c) {
            tsFar = c;
            if (!isHeroVisible || document.hidden) c.pause();
            else leavesPlaying = true;
          });

          window.tsParticles.load("hk-tsparticles-near", {
            fullScreen: { enable: false },
            fpsLimit: 30,
            detectRetina: false,
            particles: {
              number: { value: 6, density: { enable: true, area: 1450 } },
              shape: { type: "image", image: { src: ASSET_BASE + "leaf_near.png", width: 96, height: 96 } },
              opacity: { value: { min: 0.60, max: 0.90 } },
              size: { value: { min: 16, max: 28 } },
              move: { enable: true, direction: "bottom-right", speed: { min: 1.0, max: 1.85 }, straight: false, outModes: { default: "out" } },
              wobble: { enable: true, distance: 16, speed: { min: 3.5, max: 6.5 } },
              tilt: { enable: true, direction: "random", value: { min: 0, max: 360 }, animation: { enable: true, speed: 11 } },
              roll: { enable: true, darken: { enable: true, value: 18 }, speed: { min: 5, max: 9 } },
              rotate: { value: { min: 0, max: 360 }, direction: "random", animation: { enable: true, speed: 8 } }
            }
          }).then(function (c) {
            tsNear = c;
            if (!isHeroVisible || document.hidden) c.pause();
            else leavesPlaying = true;
          });
        });
      }

      syncVisibility();

      cleanupCurrent = function () {
        destroyed = true;
        stopLoop();
        window.removeEventListener("mousemove", onMouseMove);
        window.removeEventListener("mouseleave", onMouseLeave);
        window.removeEventListener("scroll", syncVisibility);
        window.removeEventListener("resize", onResize);
        document.removeEventListener("visibilitychange", syncVisibility);
        if (tsFar && tsFar.destroy) tsFar.destroy();
        if (tsNear && tsNear.destroy) tsNear.destroy();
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
