(() => {
  if (document.documentElement) {
    document.documentElement.classList.remove("mdexplore-pdf-export-mode");
  }
  document.body.classList.remove("mdexplore-pdf-export-mode");
  for (const token of Array.from(document.querySelectorAll(".mdexplore-pdf-landscape-token"))) {
    if (token instanceof HTMLElement) {
      token.remove();
    }
  }
  if (typeof window.__mdexploreRemoveMermaidRenderArtifacts === "function") {
    try {
      window.__mdexploreRemoveMermaidRenderArtifacts();
    } catch (_error) {
      // Fall through to direct stale-wrapper cleanup.
    }
  }
  for (const node of Array.from(document.querySelectorAll("[id]"))) {
    if (!(node instanceof Element)) {
      continue;
    }
    const id = String(node.id || "");
    if (id.startsWith("dmdexplore_") || id.startsWith("imdexplore_")) {
      node.remove();
    }
  }
  const pdfMermaidOverride = document.getElementById("__mdexplore_pdf_mermaid_light_override");
  if (pdfMermaidOverride && pdfMermaidOverride.parentNode) {
    pdfMermaidOverride.parentNode.removeChild(pdfMermaidOverride);
  }
  for (const toolbar of Array.from(document.querySelectorAll(".mdexplore-mermaid-toolbar[data-mdexplore-pdf-hidden='1']"))) {
    if (!(toolbar instanceof HTMLElement)) {
      continue;
    }
    toolbar.style.removeProperty("display");
    delete toolbar.dataset.mdexplorePdfHidden;
  }
  for (const viewport of Array.from(document.querySelectorAll(".mdexplore-mermaid-viewport[data-mdexplore-pdf-viewport-hidden='1']"))) {
    if (!(viewport instanceof HTMLElement)) {
      continue;
    }
    viewport.style.removeProperty("overflow");
    viewport.style.removeProperty("scrollbar-width");
    viewport.style.removeProperty("-ms-overflow-style");
    delete viewport.dataset.mdexplorePdfViewportHidden;
  }
  for (const svg of Array.from(document.querySelectorAll("svg.mdexplore-plantuml-inline[data-mdexplore-original-img]"))) {
    if (!(svg instanceof SVGElement)) {
      continue;
    }
    const original = String(svg.getAttribute("data-mdexplore-original-img") || "");
    if (!original) {
      continue;
    }
    try {
      const container = document.createElement("div");
      container.innerHTML = original;
      const replacement = container.firstElementChild;
      if (replacement instanceof HTMLImageElement) {
        svg.replaceWith(replacement);
      }
    } catch (_error) {
      // Ignore restore failures; a later preview rerender will recover.
    }
  }
  for (const fence of Array.from(document.querySelectorAll(".mdexplore-fence"))) {
    if (!(fence instanceof HTMLElement)) {
      continue;
    }
    fence.style.removeProperty("min-height");
    fence.style.removeProperty("width");
    fence.style.removeProperty("max-width");
    fence.style.removeProperty("overflow");
    delete fence.dataset.mdexplorePdfSectionWidth;
    for (const child of Array.from(fence.children)) {
      if (!(child instanceof HTMLElement)) {
        continue;
      }
      delete child.dataset.mdexplorePdfHeadingWidth;
      child.style.removeProperty("width");
      child.style.removeProperty("max-width");
      child.style.removeProperty("box-sizing");
      child.style.removeProperty("white-space");
    }
  }
  // Restore exact image styles after all fence cleanup, including repeated exports.
  for (const img of document.querySelectorAll("img[data-mdexplore-pdf-image-style]")) {
    const originalStyle = img.getAttribute("data-mdexplore-pdf-image-style");
    if (originalStyle) img.setAttribute("style", originalStyle);
    else img.removeAttribute("style");
    img.removeAttribute("data-mdexplore-pdf-image-style");
  }
  for (const block of Array.from(document.querySelectorAll(".mdexplore-print-block[data-mdexplore-print-block='1']"))) {
    if (!(block instanceof HTMLElement)) {
      continue;
    }
    const parent = block.parentNode;
    if (!parent) {
      continue;
    }
    while (block.firstChild) {
      parent.insertBefore(block.firstChild, block);
    }
    parent.removeChild(block);
  }
  const restoreRustMermaidBlocks = () => {
    if (String(window.__mdexploreMermaidBackend || "js").toLowerCase() !== "rust") {
      return 0;
    }
    const cacheByMode = window.__mdexploreMermaidSvgCacheByMode;
    const autoCache =
      cacheByMode &&
      typeof cacheByMode === "object" &&
      cacheByMode.auto &&
      typeof cacheByMode.auto === "object"
        ? cacheByMode.auto
        : null;
    let restored = 0;
    for (const block of Array.from(document.querySelectorAll(".mermaid"))) {
      if (!(block instanceof HTMLElement)) {
        continue;
      }
      const hashKey = String(
        block.getAttribute("data-mdexplore-mermaid-hash") || ""
      ).trim().toLowerCase();
      const storedMarkup =
        typeof block.__mdexploreRustSvgMarkup === "string"
          ? block.__mdexploreRustSvgMarkup
          : "";
      const cachedMarkup =
        hashKey && autoCache && typeof autoCache[hashKey] === "string"
          ? autoCache[hashKey]
          : "";
      const rustMarkup =
        storedMarkup.indexOf("<svg") >= 0 ? storedMarkup : cachedMarkup;
      if (rustMarkup.indexOf("<svg") < 0) {
        continue;
      }
      block.innerHTML = rustMarkup;
      block.__mdexploreRustSvgMarkup = rustMarkup;
      block.dataset.mdexploreMermaidRenderer = "rust";
      block.removeAttribute("data-mdexplore-mermaid-render");
      block.classList.remove("mermaid-pending", "mermaid-error", "mermaid-rust-fallback");
      block.classList.add("mermaid-ready");
      if (typeof window.__mdexploreApplyMermaidPostStyles === "function") {
        window.__mdexploreApplyMermaidPostStyles(block, "auto");
      }
      for (const rendererToggle of Array.from(
        block.querySelectorAll(".mdexplore-mermaid-renderer-toggle")
      )) {
        if (!(rendererToggle instanceof HTMLButtonElement)) {
          continue;
        }
        rendererToggle.textContent = "R";
        rendererToggle.title = "Rust renderer active; switch to JavaScript";
        rendererToggle.setAttribute("aria-label", "Switch Mermaid renderer to JavaScript");
        rendererToggle.disabled = false;
      }
      restored += 1;
    }
    return restored;
  };
  const mermaidBlockCount = Array.from(document.querySelectorAll(".mermaid")).filter(
    (block) => block instanceof HTMLElement
  ).length;
  const restoredRustCount = restoreRustMermaidBlocks();
  const restoredAllRustBlocks =
    String(window.__mdexploreMermaidBackend || "js").toLowerCase() === "rust" &&
    restoredRustCount === mermaidBlockCount;
  if (restoredAllRustBlocks) {
    // The preserved mmdr SVGs are already the desired live-preview result.
    // Mark the auto pass complete so a forced renderer pass cannot replace
    // them with Mermaid's syntax-error SVG after the PDF callback returns.
    window.__mdexploreMermaidReady = true;
    window.__mdexploreMermaidPaletteMode = "auto";
  }
  const reapplyAll = () => {
    for (const shell of Array.from(document.querySelectorAll(".mdexplore-mermaid-shell"))) {
      const fn = shell && shell.__mdexploreReapplySavedState;
      if (typeof fn !== "function") {
        continue;
      }
      try {
        fn();
      } catch (_error) {
        // Ignore per-shell restore failures.
      }
    }
  };
  if (window.__mdexploreRunClientRenderers) {
    const maybePromise = window.__mdexploreRunClientRenderers({
      mermaidMode: "auto",
      forceMermaid: !restoredAllRustBlocks,
    });
    Promise.resolve(maybePromise).then(() => reapplyAll()).catch(() => reapplyAll());
    return true;
  }
  if (window.__mdexploreRunMermaidWithMode) {
    const maybePromise = window.__mdexploreRunMermaidWithMode("auto", !restoredAllRustBlocks);
    Promise.resolve(maybePromise).then(() => reapplyAll()).catch(() => reapplyAll());
    return true;
  }
  reapplyAll();
  return false;
})();
