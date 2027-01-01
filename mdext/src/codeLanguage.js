'use strict';
// As in mdexplore-rust/src/syntax.rs: an unlabeled block is only colored if it
// confidently looks like code. Lists, output and drawings of lines stay plain.

const STRONG = [
  /^\s*(?:def|class|async\s+def|from\s+\S+\s+import|import\s+\S+)/m,
  /^\s*(?:const|let|var|function|export|interface|type)\b/m,
  /^\s*(?:package\s+main|func\s+\w+|fn\s+\w+|use\s+std::)/m,
  /^\s*(?:public|private|protected|static)\s+(?:class|void|int|string|bool)\b/m,
  /^\s*#\s*include\s*[<"]/m,
  /^\s*(?:select\b.+\bfrom\b|insert\s+into\b|update\b.+\bset\b|create\s+table\b)/mi,
  /^\s*#!\s*\/.*(?:python|bash|sh|zsh|ruby|perl|node)\b/m,
];

const WEAK = [
  [/=>|::|:=|===|!==|\b(?:None|True|False|null|true|false)\b/, 2],
  [/^\s*(?:if|for|while|switch|catch)\s*\([^\n]*\)/m, 2],
  [/[;{}]\s*(?:\/\/.*)?$/m, 2],
  [/^\s*<\/?[A-Za-z][^>]*>\s*$/m, 2],
  [/^\s*[A-Za-z_$][\w$]*\s*=\s*[^=]/m, 1],
];

const DETECT = [
  ['python', /^\s*(?:def|class|async\s+def|from\s+\S+\s+import|import\s+\S+)\b/m],
  ['bash', /^(?:\s*#!\s*\/.*(?:bash|sh|zsh)\b|\s*(?:for|while)\b.*;\s*do\s*$|\s*(?:fi|done)\s*$)/m],
  ['javascript', /^\s*(?:const|let|var|function|export)\b|=>|\bconsole\.log\s*\(/m],
  ['typescript', /^\s*(?:interface|type)\s+[A-Za-z_$]|:\s*(?:string|number|boolean)\b/m],
  ['rust', /^\s*(?:fn\s+\w+|use\s+std::|let\s+mut\b)/m],
  ['go', /^\s*(?:package\s+main|func\s+\w+\s*\()/m],
  ['java', /^\s*(?:public\s+static\s+void\s+main|public\s+class\s+\w+)/m],
  ['cpp', /^\s*#\s*include\s*[<"]|\bstd::\w+/m],
  ['sql', /^\s*(?:select\b.+\bfrom\b|insert\s+into\b|update\b.+\bset\b|create\s+table\b)/mi],
  ['html', /^\s*(?:<!doctype\s+html\b|<html\b|<div\b|<section\b|<article\b)/i],
];

/** The language of a block without a label, or '' if it may be plain text. */
function detectLanguage(code) {
  const text = String(code).trim();
  const score = STRONG.filter((pattern) => pattern.test(text)).length * 4
    + WEAK.reduce((sum, [pattern, value]) => sum + (pattern.test(text) ? value : 0), 0);
  if (text.length < 8 || score < 3) {
    return '';
  }
  try {
    const value = JSON.parse(text);
    if (value && typeof value === 'object') {
      return 'json';
    }
  } catch {
    // Not JSON.
  }
  return DETECT.find(([, pattern]) => pattern.test(text))?.[0] || '';
}

module.exports = { detectLanguage };
