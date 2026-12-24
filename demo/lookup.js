export const excluded = ".ltx_title, figure, .ltx_figure, .ltx_table, .ltx_tabular, .ltx_note, .ltx_bibliography";

// Match the text used by scripts/precompute.py. Work on a detached fragment.
function textOf(fragment) {
  fragment.querySelectorAll(excluded).forEach(node => node.remove());
  for (const math of fragment.querySelectorAll("math")) {
    math.replaceWith("$" + math.getAttribute("alttext") + "$");
  }
  return fragment.textContent.replace(/\s+/g, " ");
}

function offset(paragraph, range, end, formulas) {
  const node = end ? range.endContainer : range.startContainer;
  const position = end ? range.endOffset : range.startOffset;
  const element = node.nodeType === Node.TEXT_NODE ? node.parentElement : node;
  const math = element.closest("math");
  const prefix = document.createRange();
  prefix.selectNodeContents(paragraph);
  if (math) prefix.setEndBefore(math);
  else prefix.setEnd(node, position);
  const base = textOf(prefix.cloneContents()).trimStart().length;
  if (!math || !formulas[math.id]) return base;

  // Subscripts and superscripts can appear in a different order in TeX and MathML.
  const leaves = math.querySelectorAll("mi, mo, mn, mtext");
  const spans = formulas[math.id].filter((span, i) => span && range.intersectsNode(leaves[i]));
  if (!spans.length) return base;
  return base + (end ? Math.max(...spans.map(s => s[1])) : Math.min(...spans.map(s => s[0])));
}

// The file groups spans by paragraph, then length, then first token (zero-based).
export function spanIndex(n, first, last) {
  const shorter = last - first;
  return shorter * (2 * n - shorter + 1) / 2 + first;
}

export async function loadLookup(paper) {
  const [index, data] = await Promise.all([
    fetch("tokens.json").then(r => r.json()),
    fetch("highlights.bin").then(r => r.arrayBuffer())
  ]);
  const winners = new Uint8Array(data);
  const paragraphs = index.ids.map(id => document.getElementById(id));
  const texts = paragraphs.map(p => textOf(p.cloneNode(true)).trim());
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(texts.join("\n\n")));
  const hash = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
  if (hash !== index.sha256 || paragraphs.some(p => !paper.contains(p))) {
    throw new Error("Paper and token index differ");
  }

  let size = 0;
  const bases = index.ends.map((ends, i) => {
    const base = size;
    if (i) size += ends.length * (ends.length + 1) / 2;
    if (winners.subarray(base, size).some(id => id >= i)) throw new Error("Invalid paragraph ID");
    return base;
  });
  if (size !== winners.length) throw new Error("Incomplete highlight table");

  function lookup(paragraph, range) {
    const i = paragraphs.indexOf(paragraph);
    const ends = index.ends[i];
    let a = offset(paragraph, range, false, index.formulas);
    let b = Math.min(texts[i].length, offset(paragraph, range, true, index.formulas));
    if (texts[i][a] === " ") a++;
    if (texts[i][b - 1] === " ") b--;
    if (a >= b) return;
    const first = ends.findIndex(x => x > a);
    const last = ends.findIndex(x => x >= b);
    return paragraphs[winners[bases[i] + spanIndex(ends.length, first, last)]];
  }
  return { paragraphs, lookup };
}
