// Shared helpers for every page.

// ---- theme: dark by default, remembered in this browser ----
(function () {
  let t = "dark";
  try { t = localStorage.getItem("lm-theme") || "dark"; } catch {}
  document.documentElement.dataset.theme = t;
})();

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("lm-theme", next); } catch {}
  document.querySelectorAll(".theme-btn").forEach((b) => (b.textContent = next === "dark" ? "☀" : "☾"));
}

async function api(path, options = {}) {
  const opts = { credentials: "same-origin", ...options };
  if (opts.body && !(opts.body instanceof FormData) && typeof opts.body !== "string") {
    opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
    opts.body = JSON.stringify(opts.body);
  }
  const res = await fetch(path, opts);
  if (res.status === 401 && location.pathname !== "/login") {
    location.href = "/login";
    throw new Error("Please log in");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => x.msg).join(", ") : d || res.statusText);
  }
  return data;
}

function fmt(seconds) {
  if (seconds == null || isNaN(seconds)) return "--:--";
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  const p = (n) => String(n).padStart(2, "0");
  return h ? `${p(h)}:${p(m)}:${p(sec)}` : `${p(m)}:${p(sec)}`;
}

function esc(text) {
  const d = document.createElement("div");
  d.textContent = text == null ? "" : String(text);
  return d.innerHTML;
}

// Markdown -> safe HTML (marked + DOMPurify are in /static/vendor).
function md(text) {
  return DOMPurify.sanitize(marked.parse(text || ""));
}

function toast(text) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = text;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 1800);
}

async function renderNav(active) {
  const me = await api("/api/me");
  const dark = document.documentElement.dataset.theme === "dark";
  const nav = document.createElement("nav");
  nav.innerHTML = `
    <a class="brand" href="/lectures"><span class="logo">🎓</span><span>Lecture<span class="grad-text">Mind</span></span></a>
    <a class="link ${active === "lectures" ? "active" : ""}" href="/lectures">Lectures</a>
    <a class="link ${active === "evaluation" ? "active" : ""}" href="/evaluation">Evaluation</a>
    <a class="link ${active === "logs" ? "active" : ""}" href="/logs">Logs</a>
    <div class="right">
      <select id="llm" class="badge" title="Which AI writes the answers"></select>
      <span>👤 ${esc(me.username)}</span>
      <button class="icon-btn theme-btn" title="Dark / light">${dark ? "☀" : "☾"}</button>
      <button id="logout">Log out</button>
    </div>`;
  document.body.prepend(nav);
  nav.querySelector(".theme-btn").onclick = toggleTheme;
  setupLLMSwitch(nav.querySelector("#llm"));
  nav.querySelector("#logout").onclick = async () => {
    await api("/api/logout", { method: "POST" });
    location.href = "/login";
  };
  return me;
}

// ---- tiny confetti (no library) ----
function confetti() {
  const c = document.createElement("canvas");
  c.style.cssText = "position:fixed;inset:0;pointer-events:none;z-index:60";
  c.width = innerWidth;
  c.height = innerHeight;
  document.body.appendChild(c);
  const ctx = c.getContext("2d");
  const colors = ["#2dd4bf", "#818cf8", "#fbbf24", "#f472b6", "#34d399"];
  const parts = Array.from({ length: 160 }, () => ({
    x: Math.random() * c.width, y: -20 - Math.random() * c.height * 0.5,
    vx: (Math.random() - 0.5) * 4, vy: 2 + Math.random() * 4, r: 4 + Math.random() * 5,
    a: Math.random() * Math.PI, color: colors[Math.floor(Math.random() * colors.length)],
  }));
  let frames = 0;
  (function tick() {
    ctx.clearRect(0, 0, c.width, c.height);
    for (const p of parts) {
      p.x += p.vx; p.y += p.vy; p.vy += 0.05; p.a += 0.1;
      ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.a);
      ctx.fillStyle = p.color; ctx.fillRect(-p.r / 2, -p.r / 2, p.r, p.r * 0.6); ctx.restore();
    }
    if (++frames < 220) requestAnimationFrame(tick); else c.remove();
  })();
}

// ---- LLM switch: Groq (cloud, fast) or Ollama (local, free) ----
async function setupLLMSwitch(select) {
  const render = (state) => {
    select.innerHTML = state.options.map((o) =>
      `<option value="${o.id}" ${o.id === state.current ? "selected" : ""} ${o.available ? "" : "disabled"}>
        ${esc(o.label)} · ${esc(o.model)}${o.available ? "" : ` (add ${esc(o.needs)} to .env)`}</option>`).join("");
  };
  render(await api("/api/llm"));
  select.onchange = async () => {
    try {
      const state = await api("/api/llm", { method: "POST", body: { provider: select.value } });
      render(state);
      toast({ groq: "⚡ Using Groq: fast, free cloud answers", openai: "💳 Using OpenAI: fast, paid per use",
              ollama: "🏠 Using Ollama: local and offline" }[state.current]);
    } catch (e) {
      toast(e.message);
      render(await api("/api/llm"));
    }
  };
}

// ---- Left sidebar like a chat app: "+ New" and "Recents" (every lecture/PDF is a chat) ----
async function renderSidebar(activeId) {
  let collapsed = false;
  try { collapsed = localStorage.getItem("lm-sidebar") === "closed"; } catch {}
  document.body.classList.add("with-sidebar");
  document.body.classList.toggle("sidebar-closed", collapsed);

  const aside = document.createElement("aside");
  aside.className = "sidebar";
  aside.innerHTML = `
    <a class="side-new" href="/lectures" title="Upload a new video or PDF">✏️ New chat</a>
    <input type="text" class="side-search" placeholder="🔍 Search chats…" />
    <div class="side-label">Recents</div>
    <div class="side-list"></div>`;
  document.body.appendChild(aside);

  const toggle = document.createElement("button");
  toggle.className = "side-toggle icon-btn";
  toggle.title = "Show / hide chats";
  toggle.textContent = "☰";
  toggle.onclick = () => {
    const closed = document.body.classList.toggle("sidebar-closed");
    try { localStorage.setItem("lm-sidebar", closed ? "closed" : "open"); } catch {}
  };
  document.querySelector("nav")?.prepend(toggle);

  const list = aside.querySelector(".side-list");
  let lectures = [];
  const draw = () => {
    const f = aside.querySelector(".side-search").value.toLowerCase();
    const items = lectures.filter((l) => !f || (l.title + " " + (l.last_question || "")).toLowerCase().includes(f));
    list.innerHTML = items.map((l) => {
      const icon = l.kind === "pdf" ? "📄" : "🎬";
      const busy = l.status !== "ready";
      const sub = l.status === "failed" ? "⚠ failed" : busy ? `⏳ ${Math.round(l.progress * 100)}%` : (l.last_question || "No questions yet");
      const inner = `<span class="side-ico">${icon}</span><span class="side-text"><span class="side-title">${esc(l.title)}</span>
        <span class="side-sub">${esc(sub)}</span></span>`;
      return busy
        ? `<div class="side-item disabled" title="Still processing">${inner}</div>`
        : `<a class="side-item ${String(l.id) === String(activeId) ? "active" : ""}" href="/lecture/${l.id}">${inner}</a>`;
    }).join("") || '<p class="muted small" style="padding:8px 12px">No chats yet.</p>';
  };
  aside.querySelector(".side-search").oninput = draw;
  const load = async () => {
    lectures = await api("/api/lectures");
    draw();
    if (lectures.some((l) => l.status === "processing" || l.status === "uploaded")) setTimeout(load, 4000);
  };
  await load();
  return { refresh: load };
}
