/* ==========================================================
   OMR-OCR Reader — Main Script
   Handles file selection, uploads, progress, and downloads
========================================================== */

// ── Helpers ──────────────────────────────────────────────────────────────────

function formatBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
}

function escapeHtml(str) {
    return str
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function shortId(len = 8) {
    return Math.random().toString(36).slice(2, 2 + len).toUpperCase();
}

function getFilenameFromResponse(response, fallback) {
    try {
        const cd = response.headers.get('Content-Disposition');
        if (cd) {
            const m = cd.match(/filename[^;=\n]*=((['"]).*?\2|[^;\n]*)/);
            if (m && m[1]) {
                return m[1].replace(/['"]/g, '');
            }
        }
    } catch (err) {
        console.error("Error reading filename from response headers:", err);
    }
    return fallback;
}

function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 3000);
}

function animateProgressBar(fillEl, labelEl, target, durationMs) {
    let current = 0;
    const step = target / (durationMs / 80);
    const timer = setInterval(() => {
        current = Math.min(current + step, target);
        fillEl.style.width = current + '%';
        if (labelEl) labelEl.textContent = Math.round(current) + '%';
        if (current >= target) clearInterval(timer);
    }, 80);
    return timer;
}


// ── State ─────────────────────────────────────────────────────────────────────

const state = {
    candidates: { files: [], blob: null, filename: null, jobId: shortId(), done: false },
    evaluators: { files: [], blob: null, filename: null, jobId: shortId(), done: false },
};

let mergeBlob = null;
let mergeFilename = null;
let mergeStartTime = null;


// ── File Selection Logic ───────────────────────────────────────────────────────

function setupFileInput(flowName) {
    const inputEl   = document.getElementById(`files-${flowName}`);
    const dropzone  = document.getElementById(`dropzone-${flowName}`);
    const fileList  = document.getElementById(`filelist-${flowName}`);
    const countRow  = document.getElementById(`count-${flowName}`);
    const countLbl  = document.getElementById(`count-label-${flowName}`);
    const clearBtn  = document.getElementById(`clear-${flowName}`);
    const genBtn    = document.getElementById(`btn-${flowName}`);
    const s         = state[flowName];

    function renderFileList() {
        fileList.innerHTML = '';
        s.files.forEach((f, i) => {
            const chip = document.createElement('div');
            chip.className = 'file-chip';
            chip.innerHTML = `
                <span class="chip-name">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
                        <polyline points="14 2 14 8 20 8"/>
                    </svg>
                    <span title="${escapeHtml(f.name)}">${escapeHtml(f.name)}</span>
                </span>
                <span class="chip-meta">
                    <span class="chip-size">${formatBytes(f.size)}</span>
                    <button class="chip-remove" data-idx="${i}" aria-label="Remove file">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
                            <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
                        </svg>
                    </button>
                </span>`;
            fileList.appendChild(chip);
        });

        // Remove individual file
        fileList.querySelectorAll('.chip-remove').forEach(btn => {
            btn.addEventListener('click', () => {
                s.files.splice(parseInt(btn.dataset.idx), 1);
                renderFileList();
                updateCountRow();
            });
        });

        updateCountRow();
    }

    function updateCountRow() {
        if (s.files.length > 0) {
            countRow.classList.remove('hidden');
            countLbl.textContent = `${s.files.length} file${s.files.length > 1 ? 's' : ''} selected`;
            genBtn.disabled = false;
        } else {
            countRow.classList.add('hidden');
            genBtn.disabled = true;
        }
    }

    function addFiles(newFiles) {
        const existing = new Set(s.files.map(f => f.name + f.size));
        Array.from(newFiles).forEach(f => {
            if (!existing.has(f.name + f.size)) {
                s.files.push(f);
                existing.add(f.name + f.size);
            }
        });
        renderFileList();
    }

    // Input change
    inputEl.addEventListener('change', () => addFiles(inputEl.files));

    // Drag & drop
    dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('drag-over'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag-over'));
    dropzone.addEventListener('drop', e => {
        e.preventDefault();
        dropzone.classList.remove('drag-over');
        addFiles(e.dataTransfer.files);
    });

    // Clear all
    clearBtn.addEventListener('click', () => {
        s.files = [];
        inputEl.value = '';
        renderFileList();
    });
}


// ── Upload & Process Flow ─────────────────────────────────────────────────────

function setupProcessFlow(flowName, endpoint) {
    const genBtn     = document.getElementById(`btn-${flowName}`);
    const statusBar  = document.getElementById(`status-${flowName}`);
    const inlineProg = document.getElementById(`prog-${flowName}`);
    const progFill   = document.getElementById(`progfill-${flowName}`);
    const dlBtn      = document.getElementById(`download-${flowName}`);
    const s          = state[flowName];

    genBtn.addEventListener('click', async () => {
        if (s.files.length === 0) return;

        // Build FormData
        const fd = new FormData();
        s.files.forEach(f => fd.append('files', f));

        // UI: start
        statusBar.classList.add('hidden');
        inlineProg.classList.remove('hidden');
        genBtn.disabled = true;
        progFill.style.width = '0%';

        // Animate to 85% while waiting
        const animTimer = animateProgressBar(progFill, null, 85, 6000);

        try {
            const res = await fetch(endpoint, { method: 'POST', body: fd });
            clearInterval(animTimer);

            if (!res.ok) throw new Error(await res.text());

            s.filename = getFilenameFromResponse(res, `${flowName}.csv`);
            s.blob     = await res.blob();
            s.done     = true;

            // Snap bar to 100%
            progFill.style.width = '100%';
            await new Promise(r => setTimeout(r, 400));

            // UI: done
            inlineProg.classList.add('hidden');
            statusBar.classList.remove('hidden');

            // Switch button label to "Re-Generate" now that a CSV exists
            genBtn.disabled = false;
            genBtn.innerHTML = `
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>
                Re-Generate`;

            // Wire download
            dlBtn.onclick = () => triggerDownload(s.blob, s.filename);

            checkMergeUnlock();

        } catch (err) {
            clearInterval(animTimer);
            inlineProg.classList.add('hidden');
            genBtn.disabled = false;
            alert(`Processing failed: ${err.message}`);
        }
    });
}


// ── Merge Unlock ──────────────────────────────────────────────────────────────

function checkMergeUnlock() {
    const btn  = document.getElementById('btn-merge');
    const hint = document.getElementById('merge-hint');

    if (state.candidates.done && state.evaluators.done) {
        btn.disabled = false;
        hint.textContent = 'Both CSVs ready — click to merge into one consolidated report';
    } else if (state.candidates.done) {
        hint.textContent = 'Sheet 1 CSV ready — generate the Sheet 2 CSV to enable merging';
    } else if (state.evaluators.done) {
        hint.textContent = 'Sheet 2 CSV ready — generate the Sheet 1 CSV to enable merging';
    }
}


// ── Merge Flow ────────────────────────────────────────────────────────────────

function setupMergeFlow() {
    const btn           = document.getElementById('btn-merge');
    const resultsSection = document.getElementById('results-section');
    const mergeProgCard = document.getElementById('merge-progress-card');
    const spinner       = document.getElementById('merge-spinner');
    const doneIcon      = document.getElementById('merge-done-icon');
    const mergeTitle    = document.getElementById('merge-title');
    const mergeSub      = document.getElementById('merge-sub');
    const mergeFill     = document.getElementById('merge-prog-fill');
    const mergePctLbl   = document.getElementById('merge-prog-label');
    const mergeElapsed  = document.getElementById('merge-elapsed');
    const extractCard   = document.getElementById('extraction-card');
    const extractionSub = document.getElementById('extraction-sub');
    const dlFinalBtn    = document.getElementById('download-final');
    const newBatchBtn   = document.getElementById('btn-new-batch');

    btn.addEventListener('click', async () => {
        if (!state.candidates.done || !state.evaluators.done) return;

        // Show results section & merge progress
        resultsSection.classList.remove('hidden');
        mergeProgCard.classList.remove('hidden');
        extractCard.classList.add('hidden');

        // Scroll into view
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

        // Build FormData from stored blobs
        const fd = new FormData();
        fd.append('candidate_csv', state.candidates.blob, state.candidates.filename);
        fd.append('evaluator_csv', state.evaluators.blob, state.evaluators.filename);

        btn.disabled = true;
        mergeFill.style.width = '0%';
        mergePctLbl.textContent = '0%';
        mergeStartTime = Date.now();

        // Elapsed ticker
        const elapsedTimer = setInterval(() => {
            const elapsed = ((Date.now() - mergeStartTime) / 1000).toFixed(1);
            mergeElapsed.textContent = `Elapsed: ${elapsed}s`;
        }, 200);

        // Progress animation to 90%
        const animTimer = animateProgressBar(mergeFill, mergePctLbl, 90, 5000);

        try {
            const res = await fetch('/api/merge', { method: 'POST', body: fd });
            clearInterval(animTimer);
            clearInterval(elapsedTimer);

            if (!res.ok) {
                const rawErr = await res.text();
                let msg = res.statusText;
                try {
                    const parsed = JSON.parse(rawErr);
                    msg = parsed.error || msg;
                } catch (_) {
                    if (rawErr) msg = rawErr;
                }
                throw new Error(msg);
            }

            mergeFilename = getFilenameFromResponse(res, 'merged_report.csv');
            mergeBlob = await res.blob();

            const elapsed = ((Date.now() - mergeStartTime) / 1000).toFixed(1);

            // Snap to 100%
            mergeFill.style.width = '100%';
            mergePctLbl.textContent = '100%';
            mergeElapsed.textContent = `Elapsed: ${elapsed}s`;
            await new Promise(r => setTimeout(r, 500));

            // Update merge card to "complete"
            spinner.classList.add('hidden');
            doneIcon.classList.remove('hidden');
            mergeTitle.textContent = 'Merge Complete!';
            mergeSub.textContent = `Merged ${state.candidates.files.length + state.evaluators.files.length} sheet batch`;

            // Parse row count from CSV
            const text = await mergeBlob.text();
            const lines = text.trim() ? Math.max(0, text.trim().split('\n').length - 1) : 0; // subtract header

            // Re-create blob (already consumed text)
            mergeBlob = new Blob([text], { type: 'text/csv' });

            // Populate summary table
            document.getElementById('stat-merge-id').textContent = shortId(8).toLowerCase();
            document.getElementById('stat-cand-id').textContent  = state.candidates.jobId.toLowerCase();
            document.getElementById('stat-eval-id').textContent  = state.evaluators.jobId.toLowerCase();
            document.getElementById('stat-records').textContent  = lines;
            document.getElementById('stat-time').textContent     = elapsed + 's';
            extractionSub.textContent = `${lines} consolidated record(s) — download the final CSV below`;

            // Show extraction card
            await new Promise(r => setTimeout(r, 600));
            extractCard.classList.remove('hidden');
            extractCard.scrollIntoView({ behavior: 'smooth', block: 'start' });

            // Wire download
            dlFinalBtn.onclick = () => triggerDownload(mergeBlob, mergeFilename);

        } catch (err) {
            clearInterval(animTimer);
            clearInterval(elapsedTimer);
            btn.disabled = false;
            alert(`Merge failed: ${err.message}`);
        }
    });

    // New Batch
    newBatchBtn.addEventListener('click', () => {
        // Reset state
        state.candidates.files = []; state.candidates.blob = null; state.candidates.done = false; state.candidates.jobId = shortId();
        state.evaluators.files = []; state.evaluators.blob = null; state.evaluators.done = false; state.evaluators.jobId = shortId();
        mergeBlob = null;

        // Reset file lists
        ['candidates', 'evaluators'].forEach(f => {
            document.getElementById(`filelist-${f}`).innerHTML = '';
            document.getElementById(`count-${f}`).classList.add('hidden');
            document.getElementById(`status-${f}`).classList.add('hidden');
            document.getElementById(`prog-${f}`).classList.add('hidden');
            const genBtn = document.getElementById(`btn-${f}`);
            genBtn.disabled = true;
            genBtn.innerHTML = `
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                Generate CSV`;
            document.getElementById(`files-${f}`).value = '';
        });

        // Reset merge
        document.getElementById('btn-merge').disabled = true;
        document.getElementById('merge-hint').textContent = 'Upload files to both cards to enable merging';
        document.getElementById('results-section').classList.add('hidden');
        document.getElementById('merge-spinner').classList.remove('hidden');
        document.getElementById('merge-done-icon').classList.add('hidden');
        document.getElementById('merge-title').textContent = 'Merging…';
        document.getElementById('merge-sub').textContent = 'Processing both CSVs, please wait';
        document.getElementById('merge-prog-fill').style.width = '0%';
        document.getElementById('merge-prog-label').textContent = '0%';
        document.getElementById('merge-elapsed').textContent = 'Elapsed: 0s';

        window.scrollTo({ top: 0, behavior: 'smooth' });
    });
}


// ── Init ──────────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    setupFileInput('candidates');
    setupFileInput('evaluators');
    setupProcessFlow('candidates', '/api/process/sheet1');
    setupProcessFlow('evaluators', '/api/process/sheet2');
    setupMergeFlow();
});
