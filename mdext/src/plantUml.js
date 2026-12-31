'use strict';

const { Worker } = require('node:worker_threads');

// C4 diagrams take PlantUML some seconds; this includes the start of the engine.
const PATIENCE_MS = 60000;
// An engine without work ends after this time, to give its memory back.
const IDLE_MS = 90000;

/** The C4 macros on the web, which are also part of the renderer. */
const C4_ADDRESS = /^([ \t]*)!include\w*[ \t]+https?:\/\/\S+\/C4-PlantUML\/\S*?(C4(?:_\w+)?)\.puml[ \t]*$/gm;

function preparePlantUml(source) {
  const text = String(source ?? '').replaceAll('\r\n', '\n').trim().replace(C4_ADDRESS, '$1!include <C4/$2>');
  return /^@start\w+/im.test(text) ? text : `@startuml\n${text}\n@enduml`;
}

/** PlantUML reports mistakes with a picture; this is what it says. */
function plantUmlError(svg) {
  if (!svg.includes('>PlantUML version ') || !svg.includes('>[From ')) {
    return '';
  }
  const texts = [...svg.matchAll(/<text\b([^>]*)>([^<]*)<\/text>/g)];
  const plain = (text) => text.replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&quot;', '"').replaceAll('&amp;', '&').trim();
  if (!texts[0]?.[2].startsWith('PlantUML version ') || !texts[1]?.[2].startsWith('[From ')) {
    return '';
  }
  const line = /\(line (\d+)/.exec(texts[1][2])?.[1];
  const reason = plain(texts.filter(([, tag]) => /\sfill="#FF0000"/i.test(tag)).pop()?.[2] || '').split('(Assumed diagram type')[0].trim();
  return reason && (line ? `${reason} (line ${line})` : reason);
}

/** Draws one diagram after the other in a thread of its own. */
class PlantUml {
  constructor(script, renderers, patience = PATIENCE_MS) {
    Object.assign(this, { script, renderers, patience });
    this.worker = null;
    this.answer = null;
    this.last = Promise.resolve();
  }

  /** `{ svg, error }`; one of them is empty. */
  draw(code) {
    const drawn = this.last.then(() => this.ask(code));
    this.last = drawn;
    return drawn;
  }

  ask(code) {
    clearTimeout(this.idle);
    return new Promise((resolve) => {
      const finish = (result) => {
        clearTimeout(timer);
        this.answer = null;
        // An engine that waits for work keeps no program running.
        this.worker?.unref();
        this.idle = setTimeout(() => this.stop(), IDLE_MS);
        this.idle.unref?.();
        resolve(result);
      };
      const giveUp = (error) => {
        this.stop();
        finish({ svg: '', error });
      };
      const timer = setTimeout(() => giveUp(`PlantUML did not finish within ${this.patience / 1000} seconds.`), this.patience);
      this.answer = ({ svg, error, fatal }) => {
        const mistake = error || plantUmlError(svg);
        if (fatal) {
          giveUp(mistake);
        } else {
          finish(mistake ? { svg: '', error: mistake } : { svg, error: '' });
        }
      };
      try {
        this.worker ||= this.start();
        this.worker.ref();
        this.worker.postMessage(code);
      } catch (error) {
        giveUp(String(error?.message || error));
      }
    });
  }

  start() {
    const worker = new Worker(this.script, {
      workerData: { renderers: this.renderers },
      // The layout engine calls itself often.
      resourceLimits: { stackSizeMb: 32, maxOldGenerationSizeMb: 1024 },
    });
    // A thread that was given up has nothing to say any more.
    const say = (result) => {
      if (worker === this.worker) {
        this.answer?.(result);
      }
    };
    worker.on('message', say);
    worker.on('error', (error) => say({ error: `PlantUML: ${error?.message || error}`, fatal: true }));
    worker.on('exit', () => {
      say({ error: 'PlantUML stopped unexpectedly.', fatal: true });
      if (worker === this.worker) {
        this.worker = null;
      }
    });
    return worker;
  }

  stop() {
    clearTimeout(this.idle);
    const { worker } = this;
    this.worker = null;
    worker?.terminate();
  }
}

module.exports = { PlantUml, preparePlantUml, plantUmlError };
