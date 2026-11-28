// Chat UI. All server text is inserted with textContent, never innerHTML.
const SAMPLES = {
  "glow-salon": ["How much is a men's haircut?", "keratin kitna ka hai?", "Do you do nail extensions?"],
  "spice-route": ["Are you open for lunch at 4 pm?", "Can I bring my own cake?", "Do you serve beer?"],
};
const $ = (id) => document.getElementById(id);
const log = $("log");
let activeController = null;
let currentTenantName = "";

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

function adminToken() {
  try { return sessionStorage.getItem("adminToken") || ""; } catch { return ""; }
}

function setAdminToken(v) {
  try {
    if (v) sessionStorage.setItem("adminToken", v);
    else sessionStorage.removeItem("adminToken");
  } catch {}
}

function renderFormattedText(container, text) {
  container.replaceChildren();
  const lines = String(text || "").split(/\r?\n/);
  let ul = null;
  const appendInline = (parent, line) => {
    const parts = line.split(/(\*\*[^*]+\*\*)/g);
    parts.forEach((part) => {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        parent.append(el("strong", null, part.slice(2, -2)));
      } else if (part) {
        parent.append(document.createTextNode(part));
      }
    });
  };
  lines.forEach((line) => {
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    if (bullet) {
      if (!ul) { ul = el("ul"); container.append(ul); }
      const li = el("li");
      appendInline(li, bullet[1]);
      ul.append(li);
    } else {
      ul = null;
      if (!line.trim()) return;
      const p = el("p");
      appendInline(p, line);
      container.append(p);
    }
  });
  if (!container.childNodes.length) container.textContent = String(text || "");
}

function renderTyping() {
  const wrap = el("span", "typing");
  wrap.setAttribute("aria-label", "Thinking");
  wrap.append(el("span"), el("span"), el("span"));
  return wrap;
}

function renderSamples() {
  const box = $("samples");
  box.replaceChildren();
  (SAMPLES[$("tenant").value] || []).forEach((s) => {
    const b = el("button", null, s);
    b.type = "button";
    b.onclick = () => { $("q").value = s; updateCharCount(); $("f").requestSubmit(); };
    box.append(b);
  });
}

function syncUrlTenant(id) {
  try {
    const u = new URL(window.location.href);
    if (id) u.searchParams.set("tenant", id);
    else u.searchParams.delete("tenant");
    history.replaceState(null, "", u);
  } catch {}
}

function syncDebugVisibility() {
  const show = $("showDebug").checked;
  document.querySelectorAll(".debug").forEach((node) => { node.hidden = !show; });
}

function showTokenBar(errMsg) {
  $("tokenBar").hidden = false;
  $("tokenInput").value = adminToken();
  const hint = $("tokenHint");
  if (errMsg) {
    hint.textContent = errMsg;
    hint.hidden = false;
  } else {
    hint.hidden = true;
  }
}

async function loadTenants() {
  const existingErr = $("tenantsError");
  if (existingErr) existingErr.remove();
  try {
    const res = await fetch("/api/tenants");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const tenants = await res.json();
    $("tenant").replaceChildren();
    tenants.forEach((t) => { const o = el("option", null, t.name); o.value = t.id; $("tenant").append(o); });
    const requested = new URLSearchParams(window.location.search).get("tenant");
    if (requested && tenants.some((t) => t.id === requested)) $("tenant").value = requested;
    currentTenantName = $("tenant").selectedOptions[0]?.textContent || "";
    syncUrlTenant($("tenant").value);
    renderSamples();
  } catch {
    const box = el("div", "msg err");
    box.id = "tenantsError";
    box.append(el("p", null, "Could not load businesses."));
    const retry = el("button", "retry-btn", "Retry");
    retry.type = "button";
    retry.onclick = loadTenants;
    box.append(retry);
    log.append(box);
  }
}

function debugText(d) {
  const rows = d.retrieved.map((h) =>
    `#${h.chunk_id} ${h.source} › ${h.heading}\n   rrf=${h.score.toFixed(4)} vec_rank=${h.vector_rank ?? "-"} sim=${h.vector_sim?.toFixed(3) ?? "-"} kw_rank=${h.keyword_rank ?? "-"}`);
  return [
    `timings ms: ${JSON.stringify(d.timings_ms)}`,
    `tokens: in=${d.usage.input_tokens} out=${d.usage.output_tokens}`,
    d.abstain_reason ? `${d.refused ? "refused" : "abstained"}: ${d.abstain_reason}` : "",
    rows.length ? "retrieved:" : "",
    ...rows,
  ].filter(Boolean).join("\n");
}

function appendRetry(bubble, question, message) {
  bubble.classList.add("err");
  bubble.replaceChildren(el("p", null, message));
  const retry = el("button", "retry-btn", "Retry");
  retry.type = "button";
  retry.onclick = () => { $("q").value = question; updateCharCount(); $("f").requestSubmit(); };
  bubble.append(retry);
}

function updateCharCount() {
  const len = $("q").value.length;
  const cc = $("charCount");
  if (len >= 220) {
    cc.textContent = `${len}/300`;
    cc.hidden = false;
  } else {
    cc.hidden = true;
  }
}

$("f").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("q").value.trim();
  if (!question || !$("tenant").value) return;
  if (activeController) activeController.abort();
  activeController = new AbortController();
  const controller = activeController;

  log.append(el("div", "msg me", question));
  $("q").value = "";
  updateCharCount();
  $("send").disabled = true;
  const bubble = el("div", "msg");
  bubble.append(renderTyping());
  log.append(bubble);
  bubble.scrollIntoView({ block: "end" });
  try {
    const headers = { "Content-Type": "application/json" };
    if ($("showDebug").checked && adminToken()) headers.Authorization = `Bearer ${adminToken()}`;
    const res = await fetch("/api/chat", {
      method: "POST",
      headers,
      body: JSON.stringify({ tenant: $("tenant").value, question }),
      signal: controller.signal,
    });
    const d = await res.json().catch(() => null);
    if (!res.ok) {
      if (res.status === 401 && $("showDebug").checked) showTokenBar("Invalid ADMIN_TOKEN — update or clear it.");
      appendRetry(bubble, question, d?.error || `Server error (${res.status}) — please try again.`);
      return;
    }
    if (!d || typeof d.answer !== "string") {
      appendRetry(bubble, question, "Unexpected server response — please try again.");
      return;
    }
    renderFormattedText(bubble, d.answer);
    if (!d.answerable) bubble.classList.add("abstain");
    if (d.citations?.length) {
      const c = el("div", "cites");
      d.citations.forEach((x) => c.append(el("span", "cite", `${x.source} › ${x.heading}`)));
      bubble.append(c);
    }
    if (d.debug) {
      const dbg = el("div", "debug", debugText(d.debug));
      dbg.hidden = !$("showDebug").checked;
      bubble.append(dbg);
    }
  } catch (err) {
    if (err?.name === "AbortError") {
      bubble.remove();
      return;
    }
    appendRetry(bubble, question, "Network error — please try again.");
  } finally {
    if (activeController === controller) activeController = null;
    $("send").disabled = false;
    bubble.scrollIntoView({ block: "end" });
    $("q").focus();
  }
});

$("tenant").addEventListener("change", () => {
  if (activeController) { activeController.abort(); activeController = null; }
  $("send").disabled = false;
  const name = $("tenant").selectedOptions[0]?.textContent || $("tenant").value;
  if (name !== currentTenantName && log.querySelector(".msg")) {
    log.append(el("div", "divider", `Switched to ${name}`));
  }
  currentTenantName = name;
  syncUrlTenant($("tenant").value);
  renderSamples();
});

$("showDebug").addEventListener("change", () => {
  syncDebugVisibility();
  if ($("showDebug").checked) {
    showTokenBar(adminToken() ? "" : "Enter ADMIN_TOKEN to include retrieval debug details.");
    if (!adminToken()) $("tokenInput").focus();
  } else {
    $("tokenBar").hidden = true;
  }
});

$("saveToken").addEventListener("click", () => {
  const val = $("tokenInput").value.trim();
  if (!val) {
    showTokenBar("Token cannot be empty.");
    return;
  }
  setAdminToken(val);
  $("tokenHint").hidden = true;
  $("tokenBar").hidden = true;
});

$("clearToken").addEventListener("click", () => {
  setAdminToken("");
  $("tokenInput").value = "";
  $("showDebug").checked = false;
  $("tokenBar").hidden = true;
  syncDebugVisibility();
});

$("q").addEventListener("input", updateCharCount);

document.addEventListener("keydown", (e) => {
  const tag = document.activeElement?.tagName;
  if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
    e.preventDefault();
    $("q").focus();
  } else if (e.key === "Escape" && document.activeElement === $("q")) {
    if ($("q").value) { $("q").value = ""; updateCharCount(); }
    else $("q").blur();
  }
});

loadTenants();
