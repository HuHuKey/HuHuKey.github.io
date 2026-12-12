'use strict';

const fs = require('fs');
const path = require('path');

const REFINED_LAYERS = [
  {
    dest: 'source/img/parallax/fast_clouds.webp',
    url: 'https://drive.google.com/uc?export=download&id=1gwds9SVY8tnWJIoOHlCPRPu7GiSUnImd'
  },
  {
    dest: 'source/img/parallax/fast_farmt.webp',
    url: 'https://drive.google.com/uc?export=download&id=1CELTWbcKo7Zqft2Z2BxoMuVl0761Y6Js'
  }
];

let synced = false;

hexo.extend.filter.register('before_generate', async function () {
  if (synced) return;
  synced = true;

  for (const item of REFINED_LAYERS) {
    try {
      const res = await fetch(item.url, { redirect: 'follow' });
      if (!res.ok) continue;
      const buf = Buffer.from(await res.arrayBuffer());
      if (buf.length > 1024 && buf.subarray(0, 4).toString('ascii') === 'RIFF') {
        const outPath = path.join(hexo.base_dir, item.dest);
        fs.mkdirSync(path.dirname(outPath), { recursive: true });
        fs.writeFileSync(outPath, buf);
      }
    } catch (err) {
      // Keep existing local asset on offline builds
    }
  }
});
