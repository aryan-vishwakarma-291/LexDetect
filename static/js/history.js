document.addEventListener("DOMContentLoaded", () => {
    let currentPage = 1;
    const rowsPerPage = 10;

    const searchInput = document.getElementById("searchInput");
    const predictionFilter = document.getElementById("predictionFilter");
    const prevBtn = document.getElementById("prevBtn");
    const nextBtn = document.getElementById("nextBtn");
    const pageInfo = document.getElementById("pageInfo");
    const resultCount = document.getElementById("resultCount");
    const noMatchesRow = document.getElementById("noMatchesRow");
    const emptyStateRow = document.getElementById("emptyStateRow");

    function getDataRows() {
        return Array.from(
            document.querySelectorAll(
                "#historyTable tbody tr:not(#emptyStateRow):not(#noMatchesRow)"
            )
        );
    }

    function getVisibleRows() {
        const search = searchInput.value.trim().toLowerCase();
        const filter = predictionFilter.value;

        return getDataRows().filter(row => {
            const filenameEl = row.querySelector(".filename");
            const predictionEl = row.querySelector(".prediction");
            const createdAtEl = row.querySelector(".created-at");
            const recordIdEl = row.querySelector(".record-id");

            const filename = filenameEl
                ? filenameEl.textContent.replace(/\s+/g, " ").trim().toLowerCase()
                : "";
            const prediction = predictionEl
                ? (predictionEl.getAttribute("data-prediction") || "")
                : "";
            const createdAt = createdAtEl
                ? createdAtEl.textContent.replace(/\s+/g, " ").trim().toLowerCase()
                : "";
            const recordId = recordIdEl
                ? recordIdEl.textContent.replace(/\s+/g, " ").trim().toLowerCase()
                : "";

            const searchableText = `${filename} ${prediction.toLowerCase()} ${createdAt} ${recordId}`;
            const matchesSearch = !search || searchableText.includes(search);
            const matchesFilter = filter === "all" || prediction === filter;

            return matchesSearch && matchesFilter;
        });
    }

    function updateSummary(visibleCount, start, end) {
        if (!resultCount) {
            return;
        }
        if (visibleCount === 0) {
            resultCount.textContent = "Showing 0 matching records";
            return;
        }
        const shownEnd = Math.min(end, visibleCount);
        const label = visibleCount === 1 ? "record" : "records";
        resultCount.textContent = `Showing ${start + 1}–${shownEnd} of ${visibleCount} ${label}`;
    }

    function displayPage() {
        const allRows = getDataRows();
        const visibleRows = getVisibleRows();
        const totalPages = Math.ceil(visibleRows.length / rowsPerPage) || 1;

        if (currentPage > totalPages) {
            currentPage = totalPages;
        }
        if (currentPage < 1) {
            currentPage = 1;
        }

        allRows.forEach(row => {
            row.style.display = "none";
        });

        const start = (currentPage - 1) * rowsPerPage;
        const end = start + rowsPerPage;

        visibleRows
            .slice(start, end)
            .forEach(row => {
                row.style.display = "";
            });

        const hasActiveFilter =
            searchInput.value.trim().length > 0 || predictionFilter.value !== "all";
        const showNoMatches =
            visibleRows.length === 0 && (allRows.length > 0 || hasActiveFilter);

        if (emptyStateRow) {
            const showEmptyState = allRows.length === 0 && !hasActiveFilter;
            emptyStateRow.classList.toggle("d-none", !showEmptyState);
            emptyStateRow.style.display = showEmptyState ? "table-row" : "none";
        }

        if (noMatchesRow) {
            noMatchesRow.classList.toggle("d-none", !showNoMatches);
            noMatchesRow.style.display = showNoMatches ? "table-row" : "none";
        }

        updateSummary(visibleRows.length, start, end);
        pageInfo.textContent = `Page ${currentPage} of ${totalPages}`;
        prevBtn.disabled = currentPage === 1;
        nextBtn.disabled = currentPage === totalPages;
    }

    function filterHistory() {
        currentPage = 1;
        displayPage();
    }

    searchInput.addEventListener("input", filterHistory);
    predictionFilter.addEventListener("change", filterHistory);

    prevBtn.addEventListener("click", () => {
        currentPage -= 1;
        displayPage();
    });

    nextBtn.addEventListener("click", () => {
        currentPage += 1;
        displayPage();
    });

    displayPage();
});
