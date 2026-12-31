/* Interactive RAG Copilot Studio, citation highlighting, feedback & eval charts */

function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str ?? "";
    return div.innerHTML;
}

function linkifyCitations(text) {
    return escapeHtml(text).replace(/\[(\d+)\]/g, (_, num) => {
        return `<a href="#source-${num}" class="cite-pill" data-highlight-source="source-${num}">[${num}]</a>`;
    });
}

document.addEventListener("DOMContentLoaded", () => {
    // Mobile sidebar
    const sb = document.getElementById("cvSidebar");
    const bd = document.getElementById("cvBackdrop");
    document.getElementById("cvSidebarToggle")?.addEventListener("click", () => {
        sb?.classList.toggle("open");
        bd?.classList.toggle("show");
    });
    bd?.addEventListener("click", () => {
        sb?.classList.remove("open");
        bd?.classList.remove("show");
    });

    // Demo login autofill
    document.getElementById("fillDemoCreds")?.addEventListener("click", () => {
        const e = document.getElementById("loginEmail");
        const p = document.getElementById("loginPassword");
        if (e && p) {
            e.value = "demo@citevault.local";
            p.value = "DemoUser123!";
        }
    });

    // Prompt chips fill question box
    const qInput = document.getElementById("ragQuestionInput");
    document.querySelectorAll(".prompt-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            if (qInput) {
                qInput.value = chip.getAttribute("data-prompt") || "";
                qInput.focus();
            }
        });
    });

    // Live RAG Query Form via Fetch API
    const form = document.getElementById("ragQueryForm");
    const answerArea = document.getElementById("ragAnswerPanel");
    const sourcesArea = document.getElementById("ragSourcesPanel");
    const askBtn = document.getElementById("ragAskBtn");

    function bindCitationHighlight() {
        document.querySelectorAll("[data-highlight-source]").forEach((el) => {
            el.addEventListener("click", (e) => {
                e.preventDefault();
                const targetId = el.getAttribute("data-highlight-source");
                document.querySelectorAll(".source-card").forEach((c) => c.classList.remove("highlight"));
                const card = document.getElementById(targetId);
                if (card) {
                    card.classList.add("highlight");
                    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
                }
            });
        });
    }

    function bindFeedbackButtons(queryId) {
        document.querySelectorAll("[data-feedback-val]").forEach((btn) => {
            btn.addEventListener("click", async () => {
                const val = Number(btn.getAttribute("data-feedback-val"));
                const resp = await fetch(`/api/v1/queries/${queryId}/feedback`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ feedback: val }),
                });
                if (resp.ok) {
                    document.querySelectorAll("[data-feedback-val]").forEach((b) => b.classList.remove("active"));
                    btn.classList.add("active");
                }
            });
        });
    }

    if (form && answerArea && sourcesArea) {
        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            const collectionId = Number(form.collection_id.value);
            const question = qInput.value.trim();
            const mode = form.mode.value;
            const topK = Number(form.top_k.value);
            if (question.length < 3) return;

            askBtn.disabled = true;
            askBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Retrieving...';
            answerArea.innerHTML = '<div class="text-center text-muted py-5"><div class="spinner-border text-primary mb-2"></div><div class="small">Running BM25 + LSA Vector Fusion...</div></div>';
            sourcesArea.innerHTML = "";

            try {
                const res = await fetch("/api/v1/query", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ collection_id: collectionId, question, mode, top_k: topK }),
                });
                const data = await res.json();
                if (!res.ok) {
                    answerArea.innerHTML = `<div class="alert alert-danger mb-0">${escapeHtml(data.detail || "Query failed.")}</div>`;
                    return;
                }

                const statusBadge = data.abstained
                    ? '<span class="badge bg-warning-subtle text-warning-emphasis border border-warning-subtle"><i class="bi bi-shield-exclamation me-1"></i>Abstained (Low Evidence)</span>'
                    : '<span class="badge bg-success-subtle text-success border border-success-subtle"><i class="bi bi-patch-check-fill me-1"></i>Grounded Answer</span>';

                answerArea.innerHTML = `
                    <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
                        <div class="d-flex flex-wrap gap-2">
                            ${statusBadge}
                            <span class="badge bg-light text-dark border">Mode: ${escapeHtml(data.mode)}</span>
                            <span class="badge bg-light text-dark border mono">${data.latency_ms} ms</span>
                        </div>
                        <div class="small text-muted">
                            Grounding: <strong class="text-success">${data.grounding_score}%</strong> &bull;
                            Confidence: <strong class="text-primary">${data.confidence_score}%</strong>
                        </div>
                    </div>
                    <div class="p-3 rounded-3 border bg-light bg-opacity-50 mb-3" style="font-size: 0.98rem; line-height: 1.65;">
                        ${linkifyCitations(data.answer)}
                    </div>
                    <div class="d-flex justify-content-between align-items-center small text-muted">
                        <span>Synthesizer: <code class="mono">${escapeHtml(data.synthesizer_backend)}</code></span>
                        <div class="btn-group btn-group-sm">
                            <button type="button" class="btn btn-outline-success" data-feedback-val="1"><i class="bi bi-hand-thumbs-up"></i> Helpful</button>
                            <button type="button" class="btn btn-outline-danger" data-feedback-val="-1"><i class="bi bi-hand-thumbs-down"></i></button>
                        </div>
                    </div>
                `;

                if (!data.citations.length) {
                    sourcesArea.innerHTML = '<div class="text-muted small py-3">No supporting chunks retrieved.</div>';
                } else {
                    sourcesArea.innerHTML = data.citations
                        .map(
                            (c) => `
                        <div class="source-card mb-2" id="source-${c.ref_id}">
                            <div class="d-flex flex-wrap justify-content-between align-items-center gap-1 mb-1">
                                <div class="fw-bold small">
                                    <span class="cite-pill me-1">[${c.ref_id}]</span>
                                    ${escapeHtml(c.filename)}
                                    <span class="text-muted fw-normal">&bull; p.${c.page_number}</span>
                                </div>
                                <span class="badge bg-primary-subtle text-primary mono">Final: ${(c.rerank_score * 100).toFixed(1)}%</span>
                            </div>
                            ${c.section_heading ? `<div class="small text-teal fw-semibold mb-1" style="color: #0d9488;">${escapeHtml(c.section_heading)}</div>` : ""}
                            <p class="small text-secondary mb-2">${escapeHtml(c.snippet)}</p>
                            <div class="d-flex flex-wrap gap-2 mono text-muted" style="font-size: 0.7rem;">
                                <span>BM25: ${(c.bm25_score * 100).toFixed(1)}%</span>
                                <span>Dense: ${(c.dense_score * 100).toFixed(1)}%</span>
                                <span>RRF: ${c.rrf_score.toFixed(4)}</span>
                            </div>
                        </div>`
                        )
                        .join("");
                }
                bindCitationHighlight();
                bindFeedbackButtons(data.query_id);
            } catch (err) {
                answerArea.innerHTML = `<div class="alert alert-danger mb-0">Request failed: ${escapeHtml(err.message)}</div>`;
            } finally {
                askBtn.disabled = false;
                askBtn.innerHTML = '<i class="bi bi-send-fill me-1"></i>Ask CiteVault';
            }
        });
    }

    // Confirm delete forms
    document.querySelectorAll("form[data-confirm]").forEach((f) => {
        f.addEventListener("submit", (e) => {
            if (!window.confirm(f.getAttribute("data-confirm"))) e.preventDefault();
        });
    });
});

function initEvalChart(runs) {
    if (typeof Chart === "undefined" || !runs || !runs.length) return;
    const ctx = document.getElementById("evalBenchmarkChart");
    if (!ctx) return;

    const labelMap = {
        bm25: "BM25 Only",
        dense: "Dense LSA Vector",
        hybrid_rrf: "Hybrid RRF + Rerank",
    };

    new Chart(ctx, {
        type: "bar",
        data: {
            labels: runs.map((r) => labelMap[r.mode] || r.mode),
            datasets: [
                { label: "Hit@1 (%)", data: runs.map((r) => Number((r.hit_at_1 * 100).toFixed(1))), backgroundColor: "#0d9488", borderRadius: 6 },
                { label: "Hit@3 (%)", data: runs.map((r) => Number((r.hit_at_3 * 100).toFixed(1))), backgroundColor: "#2563eb", borderRadius: 6 },
                { label: "MRR (%)", data: runs.map((r) => Number((r.mrr * 100).toFixed(1))), backgroundColor: "#6366f1", borderRadius: 6 },
                { label: "NDCG@5 (%)", data: runs.map((r) => Number((r.ndcg_at_5 * 100).toFixed(1))), backgroundColor: "#f59e0b", borderRadius: 6 },
                { label: "Abstention (%)", data: runs.map((r) => Number((r.abstention_accuracy * 100).toFixed(1))), backgroundColor: "#10b981", borderRadius: 6 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { beginAtZero: true, max: 100, ticks: { callback: (v) => `${v}%` }, grid: { color: "#f1f5f9" } },
                x: { grid: { display: false } },
            },
            plugins: { legend: { position: "bottom" } },
        },
    });
}
