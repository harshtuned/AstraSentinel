/* Progressive enhancement: 81-channel / 70-channel table switcher and inline SVG bar sync.
   Without JavaScript, the page displays the 81-channel summary table and both groups inside <details>. */
(function () {
  "use strict";

  function setActiveGroup(group) {
    var data = window.SITE_NUMBERS;
    if (!data || !data.values) return;

    document.querySelectorAll(".group-btn[data-group]").forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.dataset.group === group ? "true" : "false");
    });

    var meta = document.getElementById("results-group-meta");
    if (meta) {
      if (group === "70") {
        meta.textContent =
          data.values.channels_70 +
          " channels ([-1, 1] scaled) · " +
          data.values.events_70 +
          " events · " +
          data.values.rows_scored_70 +
          " scored rows";
      } else {
        meta.textContent =
          "All " +
          data.values.channels_all +
          " labelled channels · " +
          data.values.events_all +
          " events · " +
          data.values.rows_scored_all +
          " scored rows";
      }
    }

    // Filter the full-tables drawer to the active group so the open drawer stays focused
    document.querySelectorAll("[data-full-group]").forEach(function (el) {
      el.classList.toggle("is-hidden", el.dataset.fullGroup !== group);
    });

    if (window.ASTRA_CHARTS) {
      window.ASTRA_CHARTS.renderSummaryBars(group);
    }
  }

  function init() {
    var buttons = document.querySelectorAll(".group-btn[data-group]");
    if (!buttons.length) return;
    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        setActiveGroup(btn.dataset.group);
      });
    });
    setActiveGroup("81");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
