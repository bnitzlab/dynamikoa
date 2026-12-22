(() => {
  const paper = document.querySelector(".ltx_document");
  if (!paper) return;

  const excluded = ".ltx_title, figure, .ltx_figure, .ltx_table, .ltx_note, .ltx_bibliography";
  const paragraphs = [...paper.querySelectorAll(".ltx_para, .ltx_abstract p")]
    .filter(p => !p.parentElement.closest(".ltx_para") && !p.closest(excluded) && p.textContent.trim());

  const jump = document.createElement("button");
  jump.id = "dynamikoa-jump";
  jump.type = "button";
  jump.hidden = true;

  const loading = document.createElement("span");
  loading.id = "dynamikoa-loading";
  loading.setAttribute("role", "status");
  loading.setAttribute("aria-label", "Preparing highlight");
  loading.hidden = true;
  document.body.append(jump, loading);

  const header = document.querySelector(".ds-site-header, header.arxiv-html-header");
  const mockDelayMs = 900;
  let dragging;
  let pending;
  let origin;
  let passage;
  let earlier;

  function updatePosition() {
    if (!loading.hidden) {
      const line = passage.getClientRects()[0];
      if (!line) return;
      loading.style.left = `${Math.max(8, paper.getBoundingClientRect().left - 19)}px`;
      loading.style.top = `${line.top + line.height / 2}px`;
      return;
    }
    if (!earlier) return;
    const top = Math.max(0, header?.getBoundingClientRect().bottom ?? 0);
    const above = earlier.getBoundingClientRect().top < top;
    const passageTop = passage.getBoundingClientRect().top;
    const below = passageTop >= innerHeight;
    jump.hidden = !above && !below;
    jump.classList.toggle("dynamikoa-top", passageTop > innerHeight / 2);
    const target = below ? "passage" : "earlier";
    if (jump.hidden || jump.dataset.target === target) return;
    jump.dataset.target = target;
    jump.textContent = below ? "↓  Back to selection" : "↑  Earlier paragraph";
  }

  function paragraphAt(node) {
    if (!paper.contains(node)) return;
    const element = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
    if (!element.closest(excluded)) return paragraphs.find(p => p.contains(node));
  }

  function clearResult() {
    clearTimeout(pending);
    loading.hidden = true;
    earlier?.classList.remove("dynamikoa-context");
    origin?.classList.remove("dynamikoa-origin");
    earlier = null;
    origin = null;
    passage = null;
    jump.hidden = true;
  }

  // Limit native selection before Chrome paints the first frame of a drag.
  paper.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0 || event.target.closest(excluded)) return;
    const anchor = event.shiftKey && document.getSelection().anchorNode;
    const paragraph = paragraphAt(anchor || event.target) ||
      paragraphAt(document.caretPositionFromPoint(event.clientX, event.clientY)?.offsetNode);
    if (!paragraph) return;
    clearResult();
    dragging = true;
    origin = paragraph;
    origin.classList.add("dynamikoa-origin");
    document.body.classList.add("dynamikoa-selecting");
  });

  // Chrome's native triple-click can stop at inline math.
  paper.addEventListener("mousedown", event => {
    if (dragging && event.detail === 3 && event.button === 0) {
      event.preventDefault();
      document.getSelection().selectAllChildren(origin);
    }
  });

  function finishDrag() {
    if (!dragging) return;
    document.body.classList.remove("dynamikoa-selecting");
    dragging = false;
    updateSelection();
  }

  function updateSelection() {
    if (dragging) return;
    clearResult();
    const selection = document.getSelection();
    if (selection.isCollapsed) return;
    const paragraph = paragraphAt(selection.anchorNode);
    if (!paragraph) return;

    // Keyboard and programmatic selections can also cross the boundary.
    if (!paragraph.contains(selection.focusNode)) {
      const backward = selection.getRangeAt(0).startContainer === selection.focusNode;
      selection.extend(paragraph, backward ? 0 : paragraph.childNodes.length);
    }

    if (!selection.toString().trim()) return;
    origin = paragraph;
    origin.classList.add("dynamikoa-origin");
    passage = selection.getRangeAt(0);
    const previous = paragraphs[paragraphs.indexOf(paragraph) - 1];
    if (!previous) return;
    loading.hidden = false;
    updatePosition();
    pending = setTimeout(() => {
      loading.hidden = true;
      earlier = previous;
      earlier.classList.add("dynamikoa-context");
      updatePosition();
    }, mockDelayMs);
  }

  // Preserve the reader's selection when using the jump button.
  jump.addEventListener("mousedown", event => event.preventDefault());
  jump.addEventListener("click", () => {
    const target = jump.dataset.target === "earlier" ? earlier : passage;
    const rect = target.getBoundingClientRect();
    const offset = Math.max(90, (innerHeight - rect.height) / 2);
    window.scrollBy({ top: rect.top - offset, behavior: "instant" });
  });

  window.addEventListener("pointerup", finishDrag, true);
  window.addEventListener("pointercancel", finishDrag, true);
  window.addEventListener("blur", finishDrag);
  document.addEventListener("selectionchange", updateSelection);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && (passage || dragging)) {
      clearResult();
      document.getSelection().removeAllRanges();
    }
  });
  window.addEventListener("scroll", updatePosition);
  window.addEventListener("resize", updatePosition);
})();
