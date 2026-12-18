document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("analyzeForm");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const documentText = document.getElementById("documentText");
    const textCounter = document.getElementById("textCounter");
    const dropArea = document.getElementById("drop-area");
    const fileInput = document.getElementById("fileInput");
    const chooseFileBtn = document.getElementById("chooseFileBtn");
    const fileName = document.getElementById("fileName");
    const selectedFileWrapper = document.getElementById("selectedFileWrapper");
    const clearFileBtn = document.getElementById("clearFileBtn");

    function updateTextCounter() {
        if (!documentText || !textCounter) {
            return;
        }
        const raw = documentText.value;
        const trimmed = raw.trim();
        const words = trimmed ? trimmed.split(/\s+/).length : 0;
        textCounter.textContent = `${words} ${words === 1 ? "word" : "words"} · ${raw.length} chars`;
    }

    if (documentText) {
        documentText.addEventListener("input", updateTextCounter);
        updateTextCounter();
    }

    form.addEventListener("submit", () => {
        analyzeBtn.innerHTML =
            '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Analyzing Document...';
        analyzeBtn.disabled = true;
    });

    chooseFileBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    dropArea.addEventListener("click", (e) => {
        if (e.target !== fileInput && (!clearFileBtn || !clearFileBtn.contains(e.target))) {
            fileInput.click();
        }
    });

    dropArea.addEventListener("keydown", (e) => {
        if ((e.key === "Enter" || e.key === " ") && e.target === dropArea) {
            e.preventDefault();
            fileInput.click();
        }
    });

    fileInput.addEventListener("change", () => {
        showFile(fileInput.files[0]);
    });

    dropArea.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropArea.classList.add("drag-active");
    });

    dropArea.addEventListener("dragleave", () => {
        dropArea.classList.remove("drag-active");
    });

    dropArea.addEventListener("drop", (e) => {
        e.preventDefault();
        dropArea.classList.remove("drag-active");
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            fileInput.files = e.dataTransfer.files;
            showFile(fileInput.files[0]);
        }
    });

    if (clearFileBtn) {
        clearFileBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            fileInput.value = "";
            showFile(null);
        });
    }

    function showFile(file) {
        if (file) {
            fileName.textContent = file.name;
            if (selectedFileWrapper) {
                selectedFileWrapper.classList.remove("d-none");
            }
        } else {
            fileName.textContent = "";
            if (selectedFileWrapper) {
                selectedFileWrapper.classList.add("d-none");
            }
        }
    }
});
