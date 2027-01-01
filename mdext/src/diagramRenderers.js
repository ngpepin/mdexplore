'use strict';

const { expand, normalizeSvgAttributes } = require('./atlas');
const { compileDilSvg } = require('./dilSvg');

const fs = require('node:fs');
const fsp = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');
const { PlantUml, preparePlantUml } = require('./plantUml');
const { sha1 } = require('./utils');

const execFileAsync = promisify(execFile);

function normalizeEmbeddedSvgSource(source) {
  return String(source ?? '').replaceAll('\r\n', '\n').replaceAll('\r', '\n').trim();
}

function sanitizeEmbeddedSvg(source) {
  const normalized = normalizeEmbeddedSvgSource(source);
  if (!normalized) {
    return { svg: '', error: 'Embedded SVG is empty.' };
  }

  const svg = normalized
    .replace(/^\s*<\?xml[\s\S]*?\?>\s*/i, '')
    .replace(/^\s*<!doctype[\s\S]*?>\s*/i, '');
  // Only a restricted, non-executable subset of exported DIL SVG is expanded.
  let compiled;
  try {
    try { compiled = compileDilSvg(svg); }
    catch { compiled = expand(svg); }
    compiled = normalizeSvgAttributes(compiled);
  } catch (error) {
    return { svg: '', error: `Unsupported ChatGPT DIL SVG template: ${error.message}` };
  }
  compiled = compiled.replace(/\bxmlns\s*=\s*"[^"\n]*"/g,
    match => match.includes('w3.org/2000/svg') ? 'xmlns="http://www.w3.org/2000/svg"' : match);
  if (/\{#(?:each|if|await)|\{\/(?:each|if|await)\}|\$\{/.test(compiled)) {
    return { svg: '', error: 'Unsupported unexpanded ChatGPT DIL SVG template.' };
  }
  if (!/^<svg\b/i.test(compiled) || !/<\/svg\s*>\s*$/i.test(compiled)) {
    return { svg: '', error: 'Embedded SVG must have an <svg> root element.' };
  }

  compiled = compiled.replace(/^<svg\b([^>]*)>/i, (_tag, attributes) => {
    const attr = name => new RegExp('(?:^|\\s)' + name + '\\s*=\\s*(["\'])(.*?)\\1').exec(attributes)?.[2];
    let normalized = attributes;
    if (!attr('xmlns')) normalized += ' xmlns="http://www.w3.org/2000/svg"';
    if (!attr('font-family')) normalized += ' font-family="Arial, Helvetica, sans-serif"';
    const viewBox = (attr('viewBox') || '').trim().split(/[\s,]+/).map(Number);
    if (viewBox.length === 4 && viewBox.every(Number.isFinite) && viewBox[2] > 0 && viewBox[2] <= 100000 && viewBox[3] > 0 && viewBox[3] <= 100000) {
      for (const [name, value] of [['width', viewBox[2]], ['height', viewBox[3]]]) {
        if (!attr(name) || attr(name).endsWith('%')) {
          normalized = normalized.replace(new RegExp('\\s+' + name + '\\s*=\\s*["\'][^"\']*["\']', 'g'), '');
          normalized += ` ${name}="${value}"`;
        }
      }
    }
    return `<svg${normalized}>`;
  });

  // Embedded SVG is ultimately loaded through an <img> data URI rather than
  // injected as live SVG. Keep a defensive cleanup pass as well so source
  // markup cannot carry executable SVG constructs into the generated image.
  const cleaned = compiled
    .replace(/<(?:script|foreignObject|iframe|object|embed)\b[^>]*>[\s\S]*?<\/(?:script|foreignObject|iframe|object|embed)\s*>/gi, '')
    .replace(/\s+on[a-z0-9:_-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    .replace(/\s+(?:href|xlink:href|src)\s*=\s*(["'])\s*javascript:[\s\S]*?\1/gi, '')
    .replace(/\s+(?:href|xlink:href|src)\s*=\s*javascript:[^\s>]+/gi, '');
  // An SVG loaded through <img> does not inherit CSS currentColor from the
  // surrounding VS Code webview. Give standalone images a readable foreground
  // in both editor themes without changing their explicit drawing colors.
  const themed = /\bcurrentColor\b/i.test(cleaned) && !/^<svg\b[^>]*\scolor\s*=/i.test(cleaned)
    ? cleaned.replace(/(<svg\b[^>]*>)/i, '$1<style>:root{color:#111827}@media (prefers-color-scheme:dark){:root{color:#f8fafc}}</style>')
    : cleaned;
  return { svg: themed, error: '' };
}

const MMDR_TIMEOUT_MS = 10000;

const MMDR_COLORS = ['background', 'primaryColor', 'primaryBorderColor', 'primaryTextColor', 'secondaryColor',
  'tertiaryColor', 'lineColor', 'edgeLabelBackground', 'clusterBkg', 'clusterBorder', 'actorBkg', 'actorBorder',
  'actorLine', 'noteBkg', 'noteBorderColor', 'textColor'];

/** The colors of mmdr as in mdexplore-rust/src/media.rs, for each kind of page. */
const MMDR_THEMES = Object.fromEntries(Object.entries({
  dark: '191919 1e293b 93c5fd e5e7eb 172554 191919 d1d5db 191919 1f2937 94a3b8 1e293b 93c5fd d1d5db 1f2937 93c5fd e5e7eb',
  light: 'f9fafb ffffff 1f2937 111827 f1f5f9 e2e8f0 1f2937 f9fafb f1f5f9 334155 ffffff 1f2937 1f2937 eef2ff 334155 111827',
  print: 'ffffff f3f4f6 4b5563 111827 e5e7eb f9fafb 374151 ffffff f9fafb 9ca3af f3f4f6 4b5563 6b7280 f3f4f6 6b7280 111827',
}).map(([name, colors]) => [name, {
  theme: 'base',
  themeVariables: {
    ...Object.fromEntries(colors.split(' ').map((color, index) => [MMDR_COLORS[index], `#${color}`])),
    fontFamily: 'Noto Sans, DejaVu Sans, sans-serif',
  },
}]));

class DiagramRenderers {
  constructor(context, getConfiguration) {
    this.context = context;
    this.getConfiguration = getConfiguration;
    this.mermaidCache = new Map();
    this.plantUmlCache = new Map();
    this.embeddedSvgCache = new Map();
    this.mmdrPath = context.asAbsolutePath(path.join('bin', 'linux-x64', 'mmdr'));
    this.plantUml = new PlantUml(
      context.asAbsolutePath(path.join('dist', 'plantUmlWorker.js')),
      context.asAbsolutePath(path.join('vendor', 'renderers')),
    );
    this.ensureExecutable();
  }

  ensureExecutable() {
    if (process.platform !== 'linux') {
      return;
    }
    try {
      fs.chmodSync(this.mmdrPath, 0o755);
    } catch {
      // The official Mermaid needs no program.
    }
  }

  /** The program that draws Mermaid diagrams, and whether there is a choice.
   * The official Mermaid runs in the page of the preview.
   */
  mermaidChoice() {
    const choice = process.platform === 'linux' && process.arch === 'x64' && fs.existsSync(this.mmdrPath);
    const wanted = this.getConfiguration().get('mermaidBackend', 'javascript');
    return { renderer: choice && wanted === 'rust' ? 'rust' : 'javascript', choice };
  }

  /** `{ svg, error }` for a `dark`, `light` or `print` page. */
  async renderWithMmdr(source, theme) {
    const normalized = String(source ?? '').replaceAll('\r\n', '\n').trim();
    return this.runMmdr(normalized, MMDR_THEMES[theme] || MMDR_THEMES.dark);
  }

  async runMmdr(source, theme) {
    const cacheKey = sha1(`${JSON.stringify(theme)}\n${source}`);
    const cached = this.mermaidCache.get(cacheKey);
    if (cached) {
      return cached;
    }

    let tempDir = '';
    try {
      tempDir = await fsp.mkdtemp(path.join(os.tmpdir(), 'mdext-mermaid-'));
      const input = path.join(tempDir, 'diagram.mmd');
      const output = path.join(tempDir, 'diagram.svg');
      const config = path.join(tempDir, 'config.json');
      await Promise.all([
        fsp.writeFile(input, source, 'utf8'),
        fsp.writeFile(config, JSON.stringify(theme), 'utf8'),
      ]);

      const candidates = [
        ['-i', input, '-o', output, '-e', 'svg', '-c', config],
        ['-i', input, '-o', output, '-e', 'svg'],
        [input, output, '--output-format', 'svg'],
      ];
      // The first message is about the diagram, later ones about the options.
      let firstError = '';
      for (const args of candidates) {
        try {
          await execFileAsync(this.mmdrPath, args, {
            timeout: MMDR_TIMEOUT_MS,
            maxBuffer: 8 * 1024 * 1024,
          });
          const svg = (await fsp.readFile(output, 'utf8')).trim();
          if (svg.toLowerCase().includes('<svg')) {
            const result = { svg, error: '' };
            this.mermaidCache.set(cacheKey, result);
            return result;
          }
          firstError ||= 'mmdr completed without producing SVG output.';
        } catch (error) {
          if (error?.killed) {
            // It would take as long with other options.
            firstError = `mmdr did not finish within ${MMDR_TIMEOUT_MS / 1000} seconds.`;
            break;
          }
          firstError ||= String(error?.stderr || error?.message || error).trim();
        }
      }
      // Remembered as well: the preview is drawn again after every edit.
      const failure = { svg: '', error: firstError };
      this.mermaidCache.set(cacheKey, failure);
      return failure;
    } catch (error) {
      return { svg: '', error: String(error?.message || error) };
    } finally {
      if (tempDir) {
        await fsp.rm(tempDir, { recursive: true, force: true }).catch(() => undefined);
      }
    }
  }

  renderEmbeddedSvg(source) {
    const normalized = normalizeEmbeddedSvgSource(source);
    const cacheKey = sha1(normalized);
    const cached = this.embeddedSvgCache.get(cacheKey);
    if (cached) {
      return { dataUri: cached, error: '' };
    }

    const sanitized = sanitizeEmbeddedSvg(normalized);
    if (!sanitized.svg) {
      return { dataUri: '', error: sanitized.error || 'Embedded SVG rendering failed.' };
    }

    const dataUri = `data:image/svg+xml;base64,${Buffer.from(sanitized.svg, 'utf8').toString('base64')}`;
    this.embeddedSvgCache.set(cacheKey, dataUri);
    return { dataUri, error: '' };
  }

  async renderPlantUml(source) {
    if (!this.getConfiguration().get('plantUml.enabled', true)) {
      return { svg: '', error: 'PlantUML rendering is disabled in mdExt settings.' };
    }
    const normalized = preparePlantUml(source);
    const cacheKey = sha1(normalized);
    // Mistakes are remembered as well: the preview is drawn again after every edit.
    if (!this.plantUmlCache.has(cacheKey)) {
      this.plantUmlCache.set(cacheKey, this.plantUml.draw(normalized));
    }
    return this.plantUmlCache.get(cacheKey);
  }

  dispose() {
    this.plantUml.stop();
  }
}

module.exports = { DiagramRenderers, sanitizeEmbeddedSvg, MMDR_THEMES };
