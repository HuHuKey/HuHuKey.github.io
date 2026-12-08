'use strict';

/**
 * Auto Cover Plugin for Hexo Butterfly
 * - If a post contains an image in Markdown/HTML, use the first image as its cover.
 * - Otherwise, automatically generate a center-safe 4:3 editorial typography title cover SVG.
 */

const PALETTES = [
  { bg1: '#152238', bg2: '#1F3452', accent: '#E2B86B', sub: '#94A3B8' },
  { bg1: '#162624', bg2: '#213B37', accent: '#9AD4C2', sub: '#9CA3AF' },
  { bg1: '#231E2E', bg2: '#332B45', accent: '#C4B5FD', sub: '#A1A1AA' },
  { bg1: '#24201B', bg2: '#362F26', accent: '#E5B87B', sub: '#A8A29E' },
  { bg1: '#18202C', bg2: '#253244', accent: '#93C5FD', sub: '#94A3B8' }
];

function escapeXml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function hashString(str) {
  let h = 0;
  for (let i = 0; i < str.length; i++) {
    h = ((h << 5) - h + str.charCodeAt(i)) | 0;
  }
  return Math.abs(h);
}

function wrapTitle(title, maxUnitsPerLine) {
  const lines = [];
  let cur = '';
  let units = 0;
  for (const ch of String(title || '')) {
    const w = /[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]/.test(ch) ? 2 : 1.05;
    if (units + w > maxUnitsPerLine && cur.length > 0) {
      lines.push(cur.trim());
      cur = ch;
      units = w;
    } else {
      cur += ch;
      units += w;
    }
  }
  if (cur.trim()) lines.push(cur.trim());
  return lines.slice(0, 3);
}

function extractFirstImage(content) {
  if (!content) return null;
  const mdMatch = content.match(/!\[[^\]]*\]\(([^)\s"']+)(?:\s+["'][^"']*["'])?\)/);
  if (mdMatch && mdMatch[1]) return mdMatch[1];
  const htmlMatch = content.match(/<img[^>]+src=["']([^"']+)["']/i);
  if (htmlMatch && htmlMatch[1]) return htmlMatch[1];
  return null;
}

function buildTitleCoverSvg(title, category, dateStr) {
  const palette = PALETTES[hashString(title + category) % PALETTES.length];
  const lines = wrapTitle(title, 15);
  const fontSize = lines.length >= 3 ? 34 : (lines.length === 2 ? 40 : 44);
  const lineHeight = Math.round(fontSize * 1.42);
  const startY = 308 - ((lines.length - 1) * lineHeight) / 2;

  const tspans = lines
    .map((line, i) => `<text x="400" y="${Math.round(startY + i * lineHeight)}" text-anchor="middle" fill="#F8FAFC" font-family="'Noto Serif SC','PingFang SC','Microsoft YaHei',Georgia,serif" font-size="${fontSize}" font-weight="600" letter-spacing="0.5">${escapeXml(line)}</text>`)
    .join('\n  ');

  const catText = escapeXml(category || '技术笔记');
  const dateText = escapeXml(dateStr || '');

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 600" preserveAspectRatio="xMidYMid slice">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="${palette.bg1}"/>
      <stop offset="100%" stop-color="${palette.bg2}"/>
    </linearGradient>
    <radialGradient id="glow" cx="50%" cy="28%" r="55%">
      <stop offset="0%" stop-color="${palette.accent}" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="${palette.accent}" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="800" height="600" fill="url(#bg)"/>
  <rect width="800" height="600" fill="url(#glow)"/>
  <rect x="64" y="64" width="672" height="472" rx="16" fill="none" stroke="#FFFFFF" stroke-opacity="0.09" stroke-width="1.5"/>
  <text x="400" y="168" text-anchor="middle" fill="${palette.accent}" font-family="'Inter','PingFang SC',sans-serif" font-size="16" font-weight="500" letter-spacing="2.5">${catText}</text>
  <line x1="364" y1="194" x2="436" y2="194" stroke="${palette.accent}" stroke-opacity="0.55" stroke-width="1.5"/>
  ${tspans}
  <line x1="364" y1="422" x2="436" y2="422" stroke="${palette.accent}" stroke-width="2.5" stroke-linecap="round"/>
  <text x="400" y="458" text-anchor="middle" fill="${palette.sub}" fill-opacity="0.85" font-family="'JetBrains Mono',monospace" font-size="14" letter-spacing="1">${dateText}  ·  HuHuKey's Blog</text>
</svg>`;
}

const generatedCovers = new Map();

hexo.extend.filter.register('before_post_render', function (data) {
  if (data.layout !== 'post') return data;
  if (data.cover) return data;

  const firstImg = extractFirstImage(data.content);
  if (firstImg) {
    data.cover = firstImg;
    if (!data.top_img) data.top_img = firstImg;
    return data;
  }

  const slug = data.slug || String(hashString(data.title || 'post'));
  const coverPath = `img/covers/${slug}.svg`;
  const cat = Array.isArray(data.categories)
    ? data.categories[0]
    : (data.categories && data.categories.data && data.categories.data[0] ? data.categories.data[0].name : (typeof data.categories === 'string' ? data.categories : '技术笔记'));
  const dateStr = data.date ? data.date.format('YYYY.MM.DD') : '';

  generatedCovers.set(coverPath, buildTitleCoverSvg(data.title, cat, dateStr));
  data.cover = '/' + coverPath;
  return data;
});

hexo.extend.generator.register('auto_title_covers', function () {
  const routes = [];
  for (const [path, svg] of generatedCovers.entries()) {
    routes.push({ path, data: svg });
  }
  return routes;
});
