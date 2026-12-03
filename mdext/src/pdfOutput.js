'use strict';
const fs = require('node:fs/promises');
const path = require('node:path');

// Exclusive creation prevents two extension hosts from overwriting each other.
async function writeVersionedPdf(outputPath, bytes) {
  const parsed = path.parse(outputPath);
  for (let version = 0; ; version++) {
    const candidate = version ? path.join(parsed.dir, `${parsed.name} (${version})${parsed.ext}`) : outputPath;
    let handle;
    try { handle = await fs.open(candidate, 'wx'); }
    catch (error) { if (error.code === 'EEXIST') continue; throw error; }
    try {
      await handle.writeFile(bytes);
      await handle.close();
      return candidate;
    } catch (error) {
      await handle.close().catch(() => {});
      await fs.unlink(candidate).catch(() => {});
      throw error;
    }
  }
}
module.exports = { writeVersionedPdf };
