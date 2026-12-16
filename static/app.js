
const $ = id => document.getElementById(id);
let activeConversation = null, busy = false;

function toast(message) {
    const t = $("toast");
    t.textContent = message;
    t.classList.add("show");
    setTimeout(() => t.classList.remove("show"), 2600);
}

async function api(url, options = {}) {
    const res = await fetch(url, options);
    let data = {};

    try {
        data = await res.json();
    } catch {}

    if (!res.ok) {
        throw new Error(data.detail || data.error || `Request failed (${res.status})`);
    }

    return data;
}

function setView(view) {
    $("chatView").classList.toggle("hidden", view !== "chat");
    $("summaryView").classList.toggle("hidden", view !== "summary");
    $("pageTitle").textContent = view === "chat" ? "Document chat" : "AI summariser";
    document.querySelectorAll(".nav-item").forEach(b =>
        b.classList.toggle("active", b.dataset.view === view)
    );
    $("sidebar").classList.remove("open");
}

async function refreshDocs() {
    try {
        const data = await api("/api/documents");
        const docs = data.documents || [];

        $("docCount").textContent = docs.length ? `${docs.length} indexed` : "";
        $("docPill").textContent = docs.length;

        $("documentList").innerHTML = docs.length
            ? docs.map(d => `
                <div class="doc-row">
                    <div class="doc-icon">${escapeHtml(d.name.split(".").pop().toUpperCase())}</div>
                    <div class="doc-info">
                        <b title="${escapeHtml(d.name)}">${escapeHtml(d.name)}</b>
                        <small>${d.chunks} passages indexed</small>
                    </div>
                    <button class="doc-summarise" data-name="${escapeHtml(d.name)}" title="Summarise document">✧</button>
                </div>
            `).join("")
            : '<div class="empty-docs">Your uploaded files will appear here.</div>';
    } catch (e) {
        toast(e.message);
    }
}

function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    }[c]));
}

async function refreshHistory() {
    try {
        const data = await api("/api/conversations");

        $("history").innerHTML = (data.conversations || []).map(c => `
            <button class="history-item ${c.id === activeConversation ? "selected" : ""}" data-id="${c.id}">
                ${escapeHtml(c.title)}
            </button>
        `).join("");

        document.querySelectorAll(".history-item").forEach(b =>
            b.onclick = () => loadConversation(b.dataset.id)
        );
    } catch (e) {
        console.warn(e);
    }
}

function addMessage(role, content, sources = []) {
    $("welcome").classList.add("hidden");

    const el = document.createElement("div");
    el.className = `message ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = content;
    el.appendChild(bubble);

    if (sources.length) {
        const chips = document.createElement("div");
        chips.className = "sources";

        sources.forEach(s => {
            const chip = document.createElement("span");
            chip.className = "source-chip";
            chip.textContent = `${s.source}${s.page ? ` · page ${s.page}` : ""} · ${Math.round(s.score * 100)}% match`;
            chips.appendChild(chip);
        });

        el.appendChild(chips);
    }

    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.textContent = role === "user" ? "You" : "DocuMind AI";    el.appendChild(meta);

    $("messages").appendChild(el);
    $("messages").scrollTop = $("messages").scrollHeight;
}

function clearMessages() {
    $("messages").innerHTML = "";
    $("welcome").classList.remove("hidden");
}

async function loadConversation(id) {
    try {
        const data = await api(`/api/conversations/${id}`);
        activeConversation = id;
        clearMessages();

        data.messages.forEach(m =>
            addMessage(
                m.role === "assistant" ? "assistant" : "user",
                m.content,
                m.sources || []
            )
        );

        await refreshHistory();
    } catch (e) {
        toast(e.message);
    }
}

async function newChat() {
    try {
        const data = await api("/api/conversations", { method: "POST" });
        activeConversation = data.id;
        clearMessages();
        await refreshHistory();
        $("question").focus();
    } catch (e) {
        toast(e.message);
    }
}

async function uploadFiles(files) {
    for (const file of files) {
        $("uploadStatus").textContent = `Indexing ${file.name}…`;

        const form = new FormData();
        form.append("file", file);

        try {
            const data = await api("/api/upload", {
                method: "POST",
                body: form
            });
            toast(data.message);
        } catch (e) {
            toast(`${file.name}: ${e.message}`);
        }
    }

    $("uploadStatus").textContent = "PDF · TXT · MD";
    $("fileInput").value = "";
    await refreshDocs();
}

$("fileInput").addEventListener("change", e => uploadFiles(e.target.files));

$("chatForm").addEventListener("submit", async e => {
    e.preventDefault();

    const message = $("question").value.trim();
    if (!message || busy) return;

    busy = true;
    $("sendBtn").disabled = true;
    $("question").value = "";

    addMessage("user", message);

    const wait = document.createElement("div");
    wait.className = "message assistant";
    wait.innerHTML = '<div class="bubble">Thinking<span class="dots"> …</span></div>';
    $("messages").appendChild(wait);

    try {
        const data = await api("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message,
                conversation_id: activeConversation
            })
        });

        activeConversation = data.conversation_id;
        wait.remove();

        addMessage("assistant", data.answer, data.sources || []);
        await refreshHistory();
    } catch (e) {
        wait.remove();
        addMessage("assistant", `Sorry, something went wrong: ${e.message}`);
    } finally {
        busy = false;
        $("sendBtn").disabled = false;
        $("question").focus();
    }
});

$("newChat").onclick = newChat;

document.querySelectorAll(".nav-item").forEach(b =>
    b.onclick = () => setView(b.dataset.view)
);

$("mobileMenu").onclick = () => $("sidebar").classList.toggle("open");

document.querySelectorAll(".suggestions button").forEach(b =>
    b.onclick = () => {
        $("question").value = b.textContent;
        $("question").focus();
    }
);

$("summariseBtn").onclick = async () => {
    const text = $("summaryText").value.trim();

    if (text.length < 50) {
        toast("Please enter at least 50 characters.");
        return;
    }

    const btn = $("summariseBtn");
    btn.disabled = true;
    btn.textContent = "Generating…";
    $("summaryResult").classList.add("hidden");

    try {
        const data = await api("/api/summarise", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                text,
                length: $("summaryLength").value,
                format: $("summaryFormat").value
            })
        });

        $("summaryOutput").textContent = data.summary;
        $("summaryResult").classList.remove("hidden");
    } catch (e) {
        toast(e.message);
    } finally {
        btn.disabled = false;
        btn.textContent = "Generate summary ↗";
    }
};

$("copySummary").onclick = async () => {
    await navigator.clipboard.writeText($("summaryOutput").textContent);
    toast("Summary copied.");
};

$("question").addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("chatForm").requestSubmit();
    }
});

async function summariseFile(filename) {
    try {
        const d = await api("/api/summarise-document", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename })
        });

        $("summaryText").value = d.text;
        setView("summary");
        toast(`${filename} loaded into summariser.`);
    } catch (e) {
        toast(e.message);
    }
}

$("documentList").addEventListener("click", e => {
    const b = e.target.closest(".doc-summarise");
    if (b) summariseFile(b.dataset.name);
});

(async () => {
    try {
        const h = await api("/api/health");

        $("modelStatus").textContent =
            h.embedding_model.includes("gemini") ? "Gemini embeddings" : "Embeddings ready";

        if (!h.gemini_configured) {
            toast("Add GEMINI_API_KEY in environment variables to enable Gemini.");
        }

        await refreshDocs();
        await refreshHistory();
    } catch (e) {
        $("modelStatus").textContent = "Offline";
        toast(e.message);
    }
})();
