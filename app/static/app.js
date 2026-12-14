(function () {
    "use strict";

    // ---------------- Compact Density Preference ----------------
    const compactToggle = document.getElementById("compactToggle");
    if (localStorage.getItem("healthai_compact") === "1") {
        document.body.classList.add("compact");
        if (compactToggle) compactToggle.checked = true;
    }
    if (compactToggle) {
        compactToggle.addEventListener("change", function () {
            const enabled = compactToggle.checked;
            document.body.classList.toggle("compact", enabled);
            localStorage.setItem("healthai_compact", enabled ? "1" : "0");
        });
    }

    // ---------------- Mobile Sidebar Drawer ----------------
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const menuToggle = document.getElementById("menuToggle");

    function closeSidebar() {
        if (sidebar) sidebar.classList.remove("open");
        if (backdrop) backdrop.classList.remove("open");
    }

    if (menuToggle && sidebar && backdrop) {
        menuToggle.addEventListener("click", function () {
            sidebar.classList.toggle("open");
            backdrop.classList.toggle("open");
        });
        backdrop.addEventListener("click", closeSidebar);
    }

    // ---------------- Topbar Popovers ----------------
    function wirePopover(btnId, panelId, otherPanelId) {
        const btn = document.getElementById(btnId);
        const panel = document.getElementById(panelId);
        const other = document.getElementById(otherPanelId);
        if (!btn || !panel) return;
        btn.addEventListener("click", function (e) {
            e.stopPropagation();
            if (other) other.classList.remove("open");
            panel.classList.toggle("open");
        });
    }
    wirePopover("notifToggle", "notifPanel", "profilePanel");
    wirePopover("profileToggle", "profilePanel", "notifPanel");

    document.addEventListener("click", function (e) {
        ["notifPanel", "profilePanel"].forEach(function (id) {
            const el = document.getElementById(id);
            if (el && !el.contains(e.target)) el.classList.remove("open");
        });
    });

    // ---------------- Global Search Filter + Quick Jump ----------------
    const searchInput = document.getElementById("globalSearch");
    if (searchInput) {
        searchInput.addEventListener("input", function () {
            const q = searchInput.value.trim().toLowerCase();
            document.querySelectorAll("[data-search]").forEach(function (el) {
                const hay = (el.getAttribute("data-search") || "").toLowerCase();
                el.style.display = !q || hay.includes(q) ? "" : "none";
            });
        });
        searchInput.addEventListener("keydown", function (e) {
            if (e.key !== "Enter") return;
            const q = searchInput.value.trim().toLowerCase();
            if (q.includes("diab")) window.location.href = "/diabetes";
            else if (q.includes("stroke")) window.location.href = "/stroke";
            else if (q.includes("mental")) window.location.href = "/mental-health";
            else if (q.includes("hist")) window.location.href = "/history";
            else if (q.includes("about")) window.location.href = "/about";
            else if (q.includes("set")) window.location.href = "/settings";
        });
    }

    // ---------------- Prediction Form Loading State ----------------
    document.querySelectorAll("form[data-predict-form]").forEach(function (form) {
        form.addEventListener("submit", function () {
            const btn = form.querySelector('button[type="submit"]');
            if (!btn) return;
            btn.classList.add("loading");
            btn.setAttribute("disabled", "disabled");
            const label = btn.querySelector("span:last-child");
            if (label) label.textContent = "Analyzing...";
        });
    });

    // ---------------- Real Prediction Activity SVG Chart ----------------
    const chartEl = document.getElementById("activityChart");
    if (chartEl) {
        try {
            const series = JSON.parse(chartEl.getAttribute("data-series") || "[]");
            if (series.length > 0) {
                const W = 680;
                const H = 255;
                const pad = { top: 22, right: 20, bottom: 38, left: 38 };
                const innerW = W - pad.left - pad.right;
                const innerH = H - pad.top - pad.bottom;
                const maxVal = Math.max(
                    1,
                    ...series.map(function (d) {
                        return Math.max(d.diabetes || 0, d.stroke || 0, d.mental_health || 0);
                    })
                );

                chartEl.setAttribute("viewBox", "0 0 " + W + " " + H);
                const svgNS = "http://www.w3.org/2000/svg";
                chartEl.innerHTML = "";

                // Horizontal grid lines
                for (let step = 0; step <= 4; step++) {
                    const y = pad.top + (innerH * step) / 4;
                    const val = Math.round(maxVal * (1 - step / 4));
                    const line = document.createElementNS(svgNS, "line");
                    line.setAttribute("x1", pad.left);
                    line.setAttribute("x2", W - pad.right);
                    line.setAttribute("y1", y);
                    line.setAttribute("y2", y);
                    line.setAttribute("stroke", "#E2E8F0");
                    line.setAttribute("stroke-dasharray", step === 4 ? "0" : "4 4");
                    chartEl.appendChild(line);

                    const lbl = document.createElementNS(svgNS, "text");
                    lbl.setAttribute("x", pad.left - 10);
                    lbl.setAttribute("y", y + 4);
                    lbl.setAttribute("text-anchor", "end");
                    lbl.setAttribute("font-size", "12");
                    lbl.setAttribute("fill", "#788397");
                    lbl.textContent = val;
                    chartEl.appendChild(lbl);
                }

                const groupW = innerW / series.length;
                const barW = Math.min(24, Math.max(10, groupW * 0.20));

                series.forEach(function (d, idx) {
                    const cx = pad.left + groupW * idx + groupW / 2;
                    const hD = ((d.diabetes || 0) / maxVal) * innerH;
                    const hS = ((d.stroke || 0) / maxVal) * innerH;
                    const hM = ((d.mental_health || 0) / maxVal) * innerH;

                    const rD = document.createElementNS(svgNS, "rect");
                    rD.setAttribute("x", cx - barW * 1.5 - 4);
                    rD.setAttribute("y", pad.top + innerH - hD);
                    rD.setAttribute("width", barW);
                    rD.setAttribute("height", Math.max(2, hD));
                    rD.setAttribute("rx", "5");
                    rD.setAttribute("fill", "#3154CC");
                    chartEl.appendChild(rD);

                    const rS = document.createElementNS(svgNS, "rect");
                    rS.setAttribute("x", cx - barW * 0.5);
                    rS.setAttribute("y", pad.top + innerH - hS);
                    rS.setAttribute("width", barW);
                    rS.setAttribute("height", Math.max(2, hS));
                    rS.setAttribute("rx", "5");
                    rS.setAttribute("fill", "#0D9488");
                    chartEl.appendChild(rS);

                    const rM = document.createElementNS(svgNS, "rect");
                    rM.setAttribute("x", cx + barW * 0.5 + 4);
                    rM.setAttribute("y", pad.top + innerH - hM);
                    rM.setAttribute("width", barW);
                    rM.setAttribute("height", Math.max(2, hM));
                    rM.setAttribute("rx", "5");
                    rM.setAttribute("fill", "#E59A25");
                    chartEl.appendChild(rM);

                    const xLbl = document.createElementNS(svgNS, "text");
                    xLbl.setAttribute("x", cx);
                    xLbl.setAttribute("y", H - 10);
                    xLbl.setAttribute("text-anchor", "middle");
                    xLbl.setAttribute("font-size", "12");
                    xLbl.setAttribute("fill", "#788397");
                    xLbl.textContent = String(d.date).slice(5);
                    chartEl.appendChild(xLbl);
                });
            }
        } catch (err) {
            // Leave chart empty on malformed payload
        }
    }
})();
