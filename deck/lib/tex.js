/* Tiny TeX -> MathML converter for the deck (works offline, no library).
   Supports the subset the slides use:
     ^ _  {}  \frac \tfrac \dfrac \sqrt \hat \tilde \bar \left( \right)  \text{} \mathrm{}
     \operatorname{}  \mathcal{}  \mathbf{}  greek letters, \sum \prod with limits,
     \max \min \log \cos ... , spacing \, \; \quad \qquad, \cls{name}{...} (adds a CSS class).
   Browsers render MathML natively (Chrome/Edge 109+, Firefox, Safari).
   In the HTML write $...$ for inline maths and $$...$$ for display maths. */
(function () {
  const GREEK = {
    alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ϵ", varepsilon: "ε", zeta: "ζ", eta: "η",
    theta: "θ", kappa: "κ", lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", rho: "ρ", sigma: "σ",
    tau: "τ", phi: "ϕ", varphi: "φ", chi: "χ", psi: "ψ", omega: "ω", ell: "ℓ",
    Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Pi: "Π", Sigma: "Σ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
  };
  const UPRIGHT = new Set(["Gamma", "Delta", "Theta", "Lambda", "Pi", "Sigma", "Phi", "Psi", "Omega"]);
  const OPS = {
    cdot: "·", times: "×", approx: "≈", to: "→", rightarrow: "→", leftarrow: "←", Rightarrow: "⇒",
    le: "≤", leq: "≤", ge: "≥", geq: "≥", neq: "≠", pm: "±", in: "∈", infty: "∞", partial: "∂",
    nabla: "∇", sum: "∑", prod: "∏", int: "∫", ldots: "…", dots: "…", cdots: "⋯", propto: "∝",
    lfloor: "⌊", rfloor: "⌋", lceil: "⌈", rceil: "⌉", langle: "⟨", rangle: "⟩", mid: "∣", equiv: "≡",
    sim: "∼", circ: "∘", odot: "⊙", ast: "∗", star: "⋆", downarrow: "↓", uparrow: "↑", mapsto: "↦",
    forall: "∀", lVert: "‖", rVert: "‖", vert: "|", "{": "{", "}": "}", "|": "‖", "%": "%", "#": "#",
    "&": "&amp;", leftrightarrow: "↔", gets: "←", ll: "≪", gg: "≫",
    cap: "∩", cup: "∪", varnothing: "∅", emptyset: "∅", subset: "⊂", notin: "∉",
  };
  const BIG = new Set(["∑", "∏"]);
  const FUNCS = new Set(["max", "min", "log", "ln", "exp", "cos", "sin", "tan", "arg", "lim", "det", "sgn"]);
  const LIMFUNCS = new Set(["max", "min", "lim", "argmax", "argmin"]);
  const SPACE = { ",": "0.17em", ":": "0.22em", ";": "0.28em", " ": "0.25em", quad: "1em", qquad: "2em", "!": "-0.17em" };
  const ACCENT = { hat: "^", tilde: "~", bar: "¯", vec: "→", dot: "˙" };
  const CAL = { H: "ℋ", L: "ℒ", N: "𝒩", D: "𝒟", F: "ℱ", O: "𝒪", B: "ℬ", E: "ℰ", R: "ℛ", I: "ℐ", M: "ℳ" };
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  function tokenize(s) {
    const t = [];
    let i = 0;
    const braced = () => {            // read raw {...} at position i (after skipping spaces)
      while (s[i] === " ") i++;
      if (s[i] !== "{") return "";
      let depth = 0, j = i;
      for (; j < s.length; j++) {
        if (s[j] === "{") depth++;
        else if (s[j] === "}" && --depth === 0) break;
      }
      const out = s.slice(i + 1, j);
      i = j + 1;
      return out;
    };
    while (i < s.length) {
      const c = s[i];
      if (c === "\\") {
        let j = i + 1;
        if (/[a-zA-Z]/.test(s[j])) { while (j < s.length && /[a-zA-Z]/.test(s[j])) j++; }
        else j++;
        const name = s.slice(i + 1, j);
        i = j;
        if (name === "text" || name === "mathrm" || name === "operatorname" || name === "textrm") {
          t.push({ k: name === "text" || name === "textrm" ? "text" : "op", v: braced() });
        } else if (name === "cls") {
          t.push({ k: "cls", v: braced() });
        } else t.push({ k: "cmd", v: name });
        continue;
      }
      if (/\s/.test(c)) { i++; continue; }
      if (/[0-9]/.test(c) || (c === "." && /[0-9]/.test(s[i + 1] || ""))) {
        let j = i;
        while (j < s.length && (/[0-9]/.test(s[j]) || (s[j] === "." && /[0-9]/.test(s[j + 1] || "")) || (s[j] === "," && /[0-9]{3}/.test(s.slice(j + 1, j + 4)) && !/[0-9]/.test(s[j + 4] || "")))) j++;
        t.push({ k: "num", v: s.slice(i, j) });
        i = j;
        continue;
      }
      if (/[a-zA-Z]/.test(c)) { t.push({ k: "let", v: c }); i++; continue; }
      t.push({ k: "sym", v: c });
      i++;
    }
    return t;
  }

  function convert(src, display) {
    const T = tokenize(src);
    let i = 0;
    const isSym = (t, v) => t && t.k === "sym" && t.v === v;
    const isCmd = (t, v) => t && t.k === "cmd" && t.v === v;

    function arg() {                                 // {group} or a single atom
      if (isSym(T[i], "{")) { i++; const m = seq(); i++; return `<mrow>${m}</mrow>`; }
      return atom().xml;
    }
    function rawArgTokens() {                        // tokens inside {...} without parsing
      if (!isSym(T[i], "{")) return [T[i++]];
      i++;
      const out = [];
      let depth = 1;
      while (i < T.length) {
        if (isSym(T[i], "{")) depth++;
        if (isSym(T[i], "}") && --depth === 0) break;
        out.push(T[i++]);
      }
      i++;
      return out;
    }
    function delim() {
      const t = T[i++];
      if (!t) return "";
      if (t.k === "sym") return t.v === "." ? "" : esc(t.v === "-" ? "−" : t.v);
      if (t.k === "cmd") return OPS[t.v] || "";
      return "";
    }
    function atom() {
      const t = T[i++];
      if (!t) return { xml: "<mrow></mrow>" };
      switch (t.k) {
        case "num": return { xml: `<mn>${t.v}</mn>` };
        case "let": return { xml: `<mi>${t.v}</mi>` };
        case "text": return { xml: `<mtext>${esc(t.v)}</mtext>` };
        case "op": return { xml: `<mi mathvariant="normal">${esc(t.v)}</mi>`, lim: LIMFUNCS.has(t.v) };
        case "cls": { const inner = arg(); return { xml: `<mrow class="${esc(t.v)}">${inner}</mrow>` }; }
        case "sym": {
          const v = t.v;
          if (v === "{") { const m = seq(); i++; return { xml: `<mrow>${m}</mrow>` }; }
          if (v === "-") return { xml: "<mo>−</mo>" };
          if (v === "'") return { xml: "<mo>′</mo>" };
          if ("()[]|".includes(v)) return { xml: `<mo stretchy="false">${v}</mo>` };
          if (v === "~") return { xml: '<mspace width="0.33em"></mspace>' };
          return { xml: `<mo>${esc(v)}</mo>` };
        }
      }
      const c = t.v;                                  // command
      if (c === "frac" || c === "tfrac" || c === "dfrac") {
        const a = arg(), b = arg();
        const f = `<mfrac>${a}${b}</mfrac>`;
        return { xml: c === "tfrac" ? `<mstyle displaystyle="false" scriptlevel="0">${f}</mstyle>` : f };
      }
      if (c === "sqrt") return { xml: `<msqrt>${arg()}</msqrt>` };
      if (ACCENT[c]) return { xml: `<mover accent="true">${arg()}<mo stretchy="false">${ACCENT[c]}</mo></mover>` };
      if (c === "mathcal") {
        const toks = rawArgTokens();
        return { xml: `<mi>${toks.map((x) => CAL[x.v] || x.v).join("")}</mi>` };
      }
      if (c === "mathbf" || c === "boldsymbol") return { xml: `<mrow style="font-weight:bold">${arg()}</mrow>` };
      if (c === "left") {
        const open = delim();
        const m = seq();
        i++;                                          // skip \right
        const close = delim();
        return { xml: `<mrow>${open ? `<mo fence="true" stretchy="true">${open}</mo>` : ""}${m}${close ? `<mo fence="true" stretchy="true">${close}</mo>` : ""}</mrow>` };
      }
      if (c in SPACE) return { xml: `<mspace width="${SPACE[c]}"></mspace>` };
      if (GREEK[c]) return { xml: UPRIGHT.has(c) ? `<mi mathvariant="normal">${GREEK[c]}</mi>` : `<mi>${GREEK[c]}</mi>` };
      if (FUNCS.has(c)) return { xml: `<mi mathvariant="normal">${c}</mi>`, lim: LIMFUNCS.has(c) };
      if (OPS[c]) {
        const big = BIG.has(OPS[c]);
        return { xml: big ? `<mo largeop="true" movablelimits="true">${OPS[c]}</mo>` : `<mo>${OPS[c]}</mo>`, lim: big };
      }
      if (c === "\\") return { xml: '<mspace linebreak="newline"></mspace>' };
      return { xml: `<mtext>\\${esc(c)}</mtext>` };
    }
    function scripted() {
      const base = atom();
      let sub = null, sup = null;
      while (isSym(T[i], "^") || isSym(T[i], "_")) {
        const which = T[i++].v;
        const a = arg();
        if (which === "^") sup = a; else sub = a;
      }
      if (!sub && !sup) return base.xml;
      if (base.lim && display) {
        if (sub && sup) return `<munderover>${base.xml}${sub}${sup}</munderover>`;
        return sub ? `<munder>${base.xml}${sub}</munder>` : `<mover>${base.xml}${sup}</mover>`;
      }
      if (sub && sup) return `<msubsup>${base.xml}${sub}${sup}</msubsup>`;
      return sub ? `<msub>${base.xml}${sub}</msub>` : `<msup>${base.xml}${sup}</msup>`;
    }
    function seq() {
      let out = "";
      while (i < T.length && !isSym(T[i], "}") && !isCmd(T[i], "right")) out += scripted();
      return out;
    }
    const body = seq();
    return `<math${display ? ' display="block"' : ""}><mrow>${body}</mrow></math>`;
  }

  /* Replace $...$ and $$...$$ in every text node under root. */
  function render(root) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) => (n.nodeValue.includes("$") && !n.parentElement.closest("script,style,textarea,.notex")
        ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT),
    });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    for (const n of nodes) {
      const parts = n.nodeValue.split(/(\$\$[\s\S]+?\$\$|\$[^$]+?\$)/);
      if (parts.length === 1) continue;
      const frag = document.createDocumentFragment();
      for (const p of parts) {
        if (!p) continue;
        if (p.startsWith("$$")) {
          const span = document.createElement("div");
          span.className = "math-display";
          span.innerHTML = convert(p.slice(2, -2), true);
          frag.appendChild(span);
        } else if (p.startsWith("$") && p.length > 1) {
          const span = document.createElement("span");
          span.className = "math-inline";
          span.innerHTML = convert(p.slice(1, -1), false);
          frag.appendChild(span);
        } else frag.appendChild(document.createTextNode(p));
      }
      n.parentNode.replaceChild(frag, n);
    }
  }
  window.TeX = { convert, render };
})();
