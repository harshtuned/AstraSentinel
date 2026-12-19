/* Render inline SVG comparison bars in section 5 from window.SITE_NUMBERS.
   Pure-CSS fallback bars are already present in index.html, so the page also works with JS off. */
(function () {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";

  function makeBarSvg(pct, color, label, height) {
    var clamped = Math.max(0, Math.min(100, pct));
    var svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("class", "bar-svg");
    svg.setAttribute("viewBox", "0 0 100 " + height);
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", label);

    var rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("x", "0");
    rect.setAttribute("y", "0");
    rect.setAttribute("width", clamped.toFixed(2));
    rect.setAttribute("height", String(height));
    rect.setAttribute("fill", color);
    svg.appendChild(rect);
    return svg;
  }

  function renderSummaryBars(group) {
    var data = window.SITE_NUMBERS;
    if (!data || !data.tables) return;
    var rows = data.tables["summary_" + group];
    if (!rows) return;

    var styles = getComputedStyle(document.documentElement);
    var ink = styles.getPropertyValue("--ink").trim() || "#1B1A17";
    var muted = styles.getPropertyValue("--bar-muted").trim() || "#8A877E";
    var alarm = styles.getPropertyValue("--alarm").trim() || "#E8590C";

    rows.forEach(function (row) {
      var f1Pct = row.f1Value * 100;
      var alarmPct = Math.min(row.alarmValue / 20, 1) * 100;
      var f1Color = row.isMuted ? muted : ink;

      // Desktop table row
      var tr = document.querySelector('#results-summary-body tr[data-slug="' + row.slug + '"]');
      if (tr) {
        var f1Cell = tr.querySelector('[data-col="f1-val"]');
        var f1Bar = tr.querySelector('[data-col="f1-bar"]');
        var alCell = tr.querySelector('[data-col="alarm-val"]');
        var alBar = tr.querySelector('[data-col="alarm-bar"]');
        var rf1Cell = tr.querySelector('[data-col="row-f1-val"]');

        if (f1Cell) f1Cell.textContent = row.f1;
        if (alCell) alCell.textContent = row.alarmPct;
        if (rf1Cell) rf1Cell.textContent = row.rowF1;
        if (f1Bar) {
          f1Bar.innerHTML = "";
          f1Bar.appendChild(makeBarSvg(f1Pct, f1Color, "Event F1 " + row.f1 + " out of 1.0", 8));
        }
        if (alBar) {
          alBar.innerHTML = "";
          alBar.appendChild(makeBarSvg(alarmPct, alarm, row.alarmPct + " of rows under alarm (0 to 20% scale)", 8));
        }
      }

      // Phone stacked card
      var card = document.querySelector('#results-cards [data-slug="' + row.slug + '"]');
      if (card) {
        var cF1 = card.querySelector('[data-col="f1-val"]');
        var cAl = card.querySelector('[data-col="alarm-val"]');
        var cRf1 = card.querySelector('[data-col="row-f1-val"]');
        var cF1Bar = card.querySelector('[data-col="f1-bar"]');
        var cAlBar = card.querySelector('[data-col="alarm-bar"]');

        if (cF1) cF1.textContent = row.f1;
        if (cAl) cAl.textContent = row.alarmPct;
        if (cRf1) cRf1.textContent = row.rowF1;
        if (cF1Bar) {
          cF1Bar.innerHTML = "";
          cF1Bar.appendChild(makeBarSvg(f1Pct, f1Color, "Event F1 " + row.f1 + " out of 1.0", 6));
        }
        if (cAlBar) {
          cAlBar.innerHTML = "";
          cAlBar.appendChild(makeBarSvg(alarmPct, alarm, row.alarmPct + " of rows under alarm (0 to 20% scale)", 6));
        }
      }
    });
  }

  window.ASTRA_CHARTS = { renderSummaryBars: renderSummaryBars };
})();
