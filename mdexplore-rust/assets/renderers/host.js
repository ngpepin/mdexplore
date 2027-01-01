// What the diagram scripts expect of a browser, as far as they use it.
'use strict';
globalThis.window = globalThis.self = globalThis;
globalThis.console = Object.fromEntries(['log', 'info', 'warn', 'error', 'debug', 'trace'].map((name) => [name, () => {}]));

// One drawing at a time. The application reads these after each step.
var state = '', output = '';
const finish = (text) => { if (state === 'busy') { state = 'done'; output = String(text); } };
const fail = (error) => { if (state === 'busy') { state = 'failed'; output = String((error && error.message) || error); } };

// Timers run in order of their time, without waiting for it.
const timers = [];
let clock = 0, count = 0;
globalThis.setTimeout = (run, delay = 0, ...args) => {
  timers.push({ at: clock + Math.max(0, +delay || 0), id: ++count, run: () => run(...args) });
  return count;
};
globalThis.clearTimeout = (id) => {
  const at = timers.findIndex((timer) => timer.id === id);
  if (at >= 0) timers.splice(at, 1);
};
globalThis.tick = () => {
  if (!timers.length) return false;
  let first = 0;
  for (let i = 1; i < timers.length; i++) if (timers[i].at < timers[first].at) first = i;
  const [timer] = timers.splice(first, 1);
  clock = timer.at;
  timer.run();
  return true;
};
