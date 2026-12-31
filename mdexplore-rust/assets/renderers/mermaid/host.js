// Draws with the official Mermaid, in the colours of the application.
'use strict';
const themes = {
  dark: {
    background: '#191919', primaryColor: '#1e293b', primaryBorderColor: '#93c5fd', primaryTextColor: '#e5e7eb',
    secondaryColor: '#172554', secondaryBorderColor: '#93c5fd', secondaryTextColor: '#e5e7eb',
    tertiaryColor: '#191919', tertiaryBorderColor: '#94a3b8', tertiaryTextColor: '#e5e7eb',
    lineColor: '#d1d5db', textColor: '#e5e7eb', mainBkg: '#1e293b', clusterBkg: '#1f2937', clusterBorder: '#94a3b8',
    edgeLabelBackground: '#191919', titleColor: '#e5e7eb', actorBkg: '#1e293b', actorBorder: '#93c5fd',
    actorTextColor: '#e5e7eb', actorLineColor: '#d1d5db', signalColor: '#d1d5db', signalTextColor: '#e5e7eb',
    noteBkgColor: '#1f2937', noteTextColor: '#e5e7eb', noteBorderColor: '#93c5fd',
    c4BoundaryColor: '#94a3b8',
  },
  light: {
    background: '#f9fafb', primaryColor: '#ffffff', primaryBorderColor: '#1f2937', primaryTextColor: '#111827',
    secondaryColor: '#f1f5f9', secondaryBorderColor: '#334155', secondaryTextColor: '#111827',
    tertiaryColor: '#e2e8f0', tertiaryBorderColor: '#334155', tertiaryTextColor: '#111827',
    lineColor: '#1f2937', textColor: '#111827', mainBkg: '#ffffff', clusterBkg: '#f1f5f9', clusterBorder: '#334155',
    edgeLabelBackground: '#f9fafb', titleColor: '#111827', actorBkg: '#ffffff', actorBorder: '#1f2937',
    actorTextColor: '#111827', actorLineColor: '#1f2937', signalColor: '#1f2937', signalTextColor: '#111827',
    noteBkgColor: '#eef2ff', noteTextColor: '#111827', noteBorderColor: '#334155',
  },
  print: {
    background: '#ffffff', primaryColor: '#f3f4f6', primaryBorderColor: '#4b5563', primaryTextColor: '#111827',
    secondaryColor: '#e5e7eb', secondaryBorderColor: '#6b7280', secondaryTextColor: '#111827',
    tertiaryColor: '#f9fafb', tertiaryBorderColor: '#9ca3af', tertiaryTextColor: '#111827',
    lineColor: '#374151', textColor: '#111827', mainBkg: '#f3f4f6', clusterBkg: '#f9fafb', clusterBorder: '#9ca3af',
    edgeLabelBackground: '#ffffff', titleColor: '#111827', actorBkg: '#f3f4f6', actorBorder: '#4b5563',
    actorTextColor: '#111827', actorLineColor: '#6b7280', signalColor: '#374151', signalTextColor: '#111827',
    noteBkgColor: '#f3f4f6', noteTextColor: '#111827', noteBorderColor: '#6b7280',
  },
};
// Slices of pies would otherwise have the almost equal colors of boxes. These
// are the colors that mmdr gets in ../../../src/media.rs.
const bright = '93c5fd 86efac fcd34d fca5a5 c4b5fd 67e8f9 fdba74 f9a8d4 a5b4fc bef264 5eead4 d8b4fe';
const grays = 'e5e7eb 9ca3af d1d5db 6b7280 f3f4f6 b0b5bd c4c9d1 858c98 eceef1 a6acb6 dadde2 7a818d';
for (const [name, slices, line, edge] of [
  ['dark', bright, '#0f172a', '#94a3b8'], ['light', bright, '#f9fafb', '#334155'], ['print', grays, '#ffffff', '#6b7280'],
]) {
  slices.split(' ').forEach((color, index) => { themes[name][`pie${index + 1}`] = `#${color}`; });
  Object.assign(themes[name], {
    pieOpacity: '1', pieSectionTextColor: '#0f172a', pieStrokeColor: line, pieOuterStrokeColor: edge,
    pieTitleTextColor: themes[name].textColor, pieLegendTextColor: themes[name].textColor,
  });
}
globalThis.draw = (code, theme, now) => {
  state = 'busy';
  output = '';
  const config = {
    theme: 'base',
    darkMode: theme === 'dark',
    themeVariables: { ...themes[theme], dropShadow: 'none', fontSize: '14px' },
    fontFamily: 'Noto Sans, sans-serif',
    // Text is measured with the widths of the font it will be drawn with.
    deterministic: true,
    fontTables: [fontTable],
    // Plain values: only browsers understand variables.
    output: { cssVariables: false },
  };
  mermaid.render('d', code, { config, now }).then((result) => finish(result.svg), fail);
};
