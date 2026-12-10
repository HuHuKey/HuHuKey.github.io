/* ==========================================================
   HuHuKey — Immersive Depth-of-Field & Multi-Layer Parallax Hero
   Works with Hexo Butterfly (#page-header.full_page) + PJAX
   ========================================================== */
(function () {
  'use strict';

  var activeCleanup = null;

  function initHeroParallax() {
    if (typeof activeCleanup === 'function') {
      activeCleanup();
      activeCleanup = null;
    }

    var header = document.getElementById('page-header');
    if (!header || !header.classList.contains('full_page')) return;

    var reducedMotion =
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Resolve cover image from computed background or default banner
    var bgUrl = "url('/img/banner.webp'), url('/img/hero-banner.svg')";
    var computedBg = window.getComputedStyle(header).backgroundImage;
    if (computedBg && computedBg !== 'none' && computedBg.indexOf('url(') !== -1) {
      bgUrl = computedBg;
    }

    // Remove any stale stage (e.g., after PJAX)
    var existingStage = header.querySelector('.hk-hero-stage');
    if (existingStage) existingStage.remove();

    // Build multi-layer parallax stage
    var stage = document.createElement('div');
    stage.className = 'hk-hero-stage';
    stage.setAttribute('aria-hidden', 'true');

    var farLayer = document.createElement('div');
    farLayer.className = 'hk-hero-layer hk-layer-far';
    farLayer.style.backgroundImage = bgUrl;

    var midLayer = document.createElement('div');
    midLayer.className = 'hk-hero-layer hk-layer-mid';
    midLayer.style.backgroundImage = bgUrl;

    var glowLayer = document.createElement('div');
    glowLayer.className = 'hk-hero-layer hk-layer-glow';

    var bokehCanvas = document.createElement('canvas');
    bokehCanvas.className = 'hk-hero-layer hk-layer-bokeh';

    var vignetteLayer = document.createElement('div');
    vignetteLayer.className = 'hk-hero-vignette';

    stage.appendChild(farLayer);
    stage.appendChild(midLayer);
    stage.appendChild(glowLayer);
    stage.appendChild(bokehCanvas);
    stage.appendChild(vignetteLayer);

    header.insertBefore(stage, header.firstChild);
    header.classList.add('hk-parallax-ready');

    var siteInfo = header.querySelector('#site-info');
    var scrollDown = header.querySelector('#scroll-down');

    if (reducedMotion) {
      activeCleanup = function () {
        if (stage.parentNode) stage.parentNode.removeChild(stage);
        header.classList.remove('hk-parallax-ready');
      };
      return;
    }

    // Setup Bokeh / Depth-of-Field Particle Canvas
    var ctx = bokehCanvas.getContext('2d');
    var width = 0;
    var height = 0;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var particles = [];

    function createParticles() {
      var count = width < 768 ? 22 : 42;
      particles = [];
      for (var i = 0; i < count; i++) {
        // 3 depth planes: 0 = far dust, 1 = mid sharp motes, 2 = near soft bokeh orbs
        var plane = i < count * 0.42 ? 0 : i < count * 0.78 ? 1 : 2;
        var isGold = Math.random() > 0.48;
        var radius =
          plane === 0
            ? 1.2 + Math.random() * 1.8
            : plane === 1
            ? 2.2 + Math.random() * 3.5
            : 16 + Math.random() * 32;
        var alpha =
          plane === 0
            ? 0.16 + Math.random() * 0.2
            : plane === 1
            ? 0.22 + Math.random() * 0.28
            : 0.05 + Math.random() * 0.09;
        var depthFactor = plane === 0 ? 10 : plane === 1 ? 26 : 54;

        particles.push({
          x: Math.random() * width,
          y: Math.random() * height,
          r: radius,
          vx: (Math.random() - 0.5) * (plane === 2 ? 0.24 : 0.14),
          vy: -0.06 - Math.random() * (plane === 2 ? 0.22 : 0.12),
          alpha: alpha,
          phase: Math.random() * Math.PI * 2,
          twinkleSpeed: 0.008 + Math.random() * 0.015,
          depth: depthFactor,
          plane: plane,
          color: isGold ? [226, 184, 107] : [130, 166, 216]
        });
      }
    }

    function resizeCanvas() {
      var rect = header.getBoundingClientRect();
      width = Math.max(rect.width, window.innerWidth);
      height = Math.max(rect.height, window.innerHeight);
      bokehCanvas.width = Math.round(width * dpr);
      bokehCanvas.height = Math.round(height * dpr);
      bokehCanvas.style.width = width + 'px';
      bokehCanvas.style.height = height + 'px';
      if (ctx) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      createParticles();
    }

    resizeCanvas();

    // Pointer, Gyro & Scroll state
    var targetX = 0;
    var targetY = 0;
    var currentX = 0;
    var currentY = 0;
    var scrollProgress = 0;
    var targetScroll = 0;
    var pointerActive = false;
    var lastPointerTime = 0;
    var rafId = null;
    var isVisible = true;
    var startTime = performance.now();

    function onMouseMove(e) {
      var nx = (e.clientX / window.innerWidth - 0.5) * 2;
      var ny = (e.clientY / window.innerHeight - 0.5) * 2;
      targetX = Math.max(-1, Math.min(1, nx));
      targetY = Math.max(-1, Math.min(1, ny));
      pointerActive = true;
      lastPointerTime = performance.now();
    }

    function onMouseLeave() {
      pointerActive = false;
    }

    function onDeviceOrientation(e) {
      if (e.gamma == null || e.beta == null) return;
      var nx = Math.max(-1, Math.min(1, e.gamma / 30));
      var ny = Math.max(-1, Math.min(1, (e.beta - 45) / 30));
      targetX = nx * 0.7;
      targetY = ny * 0.7;
      pointerActive = true;
      lastPointerTime = performance.now();
    }

    function updateScroll() {
      var h = header.offsetHeight || window.innerHeight;
      var y = window.scrollY || window.pageYOffset || 0;
      targetScroll = Math.max(0, Math.min(1.2, y / h));
      isVisible = y < h + 120 && !document.hidden;
    }

    function onVisibilityChange() {
      updateScroll();
    }

    function drawBokeh(px, py, sc, t) {
      if (!ctx) return;
      ctx.clearRect(0, 0, width, height);

      for (var i = 0; i < particles.length; i++) {
        var p = particles[i];
        p.x += p.vx;
        p.y += p.vy;
        p.phase += p.twinkleSpeed;

        if (p.y < -p.r * 2) {
          p.y = height + p.r * 2;
          p.x = Math.random() * width;
        }
        if (p.x < -p.r * 2) p.x = width + p.r * 2;
        if (p.x > width + p.r * 2) p.x = -p.r * 2;

        var ox = p.x + px * p.depth;
        var oy = p.y + py * (p.depth * 0.65) - sc * p.depth * 2.4;
        var pulse = 0.75 + 0.25 * Math.sin(p.phase + t * 0.0005);
        var a = p.alpha * pulse * Math.max(0, 1 - sc * 0.85);
        if (a <= 0.003) continue;

        var c = p.color;
        var grad = ctx.createRadialGradient(ox, oy, 0, ox, oy, p.r);
        if (p.plane === 2) {
          // Soft photographic bokeh disc with gentle bright rim
          grad.addColorStop(0, 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + (a * 0.55) + ')');
          grad.addColorStop(0.65, 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + (a * 0.9) + ')');
          grad.addColorStop(1, 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',0)');
        } else {
          grad.addColorStop(0, 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + a + ')');
          grad.addColorStop(0.5, 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + (a * 0.45) + ')');
          grad.addColorStop(1, 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',0)');
        }

        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(ox, oy, p.r, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    function tick(now) {
      rafId = window.requestAnimationFrame(tick);
      if (!isVisible) return;

      var elapsed = now - startTime;

      // Subtle ambient camera drift when pointer is idle
      var idleRatio = pointerActive ? Math.min(1, Math.max(0, (now - lastPointerTime - 2500) / 2500)) : 1;
      var driftX = Math.sin(elapsed * 0.00042) * 0.28;
      var driftY = Math.cos(elapsed * 0.00033) * 0.2;

      var desiredX = targetX * (1 - idleRatio) + driftX * idleRatio + driftX * 0.22 * (1 - idleRatio);
      var desiredY = targetY * (1 - idleRatio) + driftY * idleRatio + driftY * 0.22 * (1 - idleRatio);

      currentX += (desiredX - currentX) * 0.055;
      currentY += (desiredY - currentY) * 0.055;
      scrollProgress += (targetScroll - scrollProgress) * 0.1;

      var s = scrollProgress;

      // Layer 0: Far background (slow parallax + optical DoF blur that deepens on scroll)
      var farX = -currentX * 14;
      var farY = -currentY * 9 + s * 48;
      var farScale = 1.07 + s * 0.05;
      var farBlur = 3.8 + s * 7.5;
      farLayer.style.transform =
        'translate3d(' + farX.toFixed(2) + 'px, ' + farY.toFixed(2) + 'px, 0) scale(' + farScale.toFixed(4) + ')';
      farLayer.style.filter = 'blur(' + farBlur.toFixed(2) + 'px) brightness(' + (0.84 - s * 0.14).toFixed(3) + ') saturate(1.08)';

      // Layer 1: Midground focal plane (medium parallax + rack-focus radial mask tracking pointer)
      var midX = -currentX * 26;
      var midY = -currentY * 16 + s * 86;
      var midScale = 1.04 + s * 0.03;
      var focusX = 50 + currentX * 11;
      var focusY = 46 + currentY * 9;
      midLayer.style.setProperty('--focus-x', focusX.toFixed(2) + '%');
      midLayer.style.setProperty('--focus-y', focusY.toFixed(2) + '%');
      midLayer.style.transform =
        'translate3d(' + midX.toFixed(2) + 'px, ' + midY.toFixed(2) + 'px, 0) scale(' + midScale.toFixed(4) + ')';
      midLayer.style.opacity = Math.max(0, 1 - s * 0.95).toFixed(3);

      // Layer 2: Atmospheric ambient light glow
      var glowX = currentX * 24;
      var glowY = currentY * 15 - s * 36;
      glowLayer.style.transform =
        'translate3d(' + glowX.toFixed(2) + 'px, ' + glowY.toFixed(2) + 'px, 0)';

      // Layer 3: Interactive 3-plane bokeh particles
      drawBokeh(currentX, currentY, s, elapsed);

      // Layer 4: Foreground Typography 3D depth float (never breaks fixed #nav)
      if (siteInfo) {
        var titleX = currentX * 15;
        var titleY = currentY * 9 - s * 58;
        var rotY = currentX * 2.6;
        var rotX = -currentY * 2.0;
        siteInfo.style.transform =
          'perspective(1000px) translate3d(' +
          titleX.toFixed(2) +
          'px, ' +
          titleY.toFixed(2) +
          'px, 0) rotateX(' +
          rotX.toFixed(2) +
          'deg) rotateY(' +
          rotY.toFixed(2) +
          'deg)';
        siteInfo.style.opacity = Math.max(0, 1 - s * 1.35).toFixed(3);
      }

      if (scrollDown) {
        scrollDown.style.opacity = Math.max(0, 1 - s * 2.2).toFixed(3);
      }
    }

    window.addEventListener('mousemove', onMouseMove, { passive: true });
    window.addEventListener('mouseleave', onMouseLeave, { passive: true });
    window.addEventListener('deviceorientation', onDeviceOrientation, { passive: true });
    window.addEventListener('scroll', updateScroll, { passive: true });
    window.addEventListener('resize', resizeCanvas, { passive: true });
    document.addEventListener('visibilitychange', onVisibilityChange);

    updateScroll();
    rafId = window.requestAnimationFrame(tick);

    activeCleanup = function () {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseleave', onMouseLeave);
      window.removeEventListener('deviceorientation', onDeviceOrientation);
      window.removeEventListener('scroll', updateScroll);
      window.removeEventListener('resize', resizeCanvas);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      if (siteInfo) {
        siteInfo.style.transform = '';
        siteInfo.style.opacity = '';
      }
      if (scrollDown) {
        scrollDown.style.opacity = '';
      }
      if (stage.parentNode) stage.parentNode.removeChild(stage);
      header.classList.remove('hk-parallax-ready');
    };
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initHeroParallax);
  } else {
    initHeroParallax();
  }
  document.addEventListener('pjax:complete', initHeroParallax);
})();
