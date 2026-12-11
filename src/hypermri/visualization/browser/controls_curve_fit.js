// Control group "quantitative_fit": fit a relaxation or diffusion model along the
// curve axis in all voxels. The model follows the curve axis: ADC for
// b-values, T2 for echo times, T1 for inversion times. "Test fit" fits only
// the selected voxel, to check settings such as max T2 first. After the fit
// of all voxels, the result map is the overlay "quantitative_fit" and the curve
// panel draws the fit and its residual for the selected voxel. Every fit of
// all voxels is kept; "History" shows an earlier one again.
//
// Python owns model and settings (`_curve_fit_tool`, see
// hypermri.visualization.curve_fit_tool). Every input goes to Python as a
// `{type: "quantitative_fit"}` message; Python answers with a new `_curve_fit_tool`.
// The values of the selected voxel arrive as `_curve_fit_table`.

function sendCurveFit(v, action, content = {}) {
  v.model.send({ type: "quantitative_fit", action, ...content });
}

// Fit parameters with three to four significant digits, as 1.23e+4 when
// large or small.
function curveFitNumber(value) {
  if (!Number.isFinite(value)) return "–";
  return value !== 0 && (Math.abs(value) >= 1e4 || Math.abs(value) < 1e-2)
    ? value.toExponential(2)
    : String(Number(value.toPrecision(4)));
}

// Table of the selected voxel (Python's curve_fit_table): one row, from
// the test fit of this voxel or from the map; a value with a bound is
// tinted by its bound status as in the spectral fit table.
function curveFitResultTable(v) {
  const result = v.model.get("_curve_fit_table") || {};
  const columns = result.columns || [];
  if (!columns.length) {
    return element("span", "hm-csi-mask-info", "Run a test fit or a fit to see the values of the selected voxel.");
  }
  const table = element("table", "hm-csi-fit-table hm-csi-fit-results");
  const head = element("tr");
  head.append(element("th"), element("th", "", "fit"));
  for (const column of columns) head.append(element("th", "", column.label));
  table.append(head);
  const row = result.row;
  const line = element("tr");
  const swatch = element("td", "hm-csi-fit-swatch");
  swatch.style.background = "#d62728";
  line.append(swatch, element("td", "", row.label));
  row.values.forEach((value, index) => {
    line.append(resultCell(curveFitNumber(value), row.status[index]));
  });
  table.append(line);
  const box = element("div", "hm-csi-fit-results-box");
  box.append(table);
  if (row.status.some(Boolean)) {
    const legend = element("div", "hm-csi-fit-results-legend");
    for (const status of ["estimated", "at_lower_bound", "at_upper_bound"]) {
      legend.append(element("span", `hm-csi-fit-status-${status}`, FIT_STATUS_TEXT[status]));
    }
    box.append(legend);
  }
  return box;
}

function curveFitControls(v) {
  const settings = v.model.get("_curve_fit_tool") || {};
  if (!settings.offered) return [];
  const message = element("span", "hm-csi-mask-info", settings.message || "");
  const messageRow = element("div", "hm-csi-tool-row");
  messageRow.append(message);

  const items = [
    element("span", "hm-csi-control-label", `${settings.label}, axis in ${settings.axis_unit}`),
  ];
  if (settings.model === "t1") {
    const baseline = fitCheckbox(
      settings.fit_baseline,
      "Fit a constant offset B besides the amplitude A",
      (value) => sendCurveFit(v, "option", { name: "fit_baseline", value }),
    );
    items.push(labelled("baseline", baseline));
  }
  if (settings.model === "t2") {
    const maximum = fitNumber(
      settings.maximum_t2_ms,
      5,
      "Upper bound of the fitted T2 in ms; a voxel at the bound decays more slowly than it allows",
      (value) => sendCurveFit(v, "option", { name: "maximum_t2_ms", value }),
    );
    items.push(labelled("max T2 ms", maximum));
    const solver = select(
      [
        ["Least squares", "least_squares"],
        ["Golden section", "golden_section"],
      ],
      settings.solver,
    );
    solver.title = "Per-voxel solver; golden section fits every voxel at once "
      + "but does not bound S0 during optimization";
    solver.addEventListener("change", () => sendCurveFit(v, "option", { name: "solver", value: solver.value }));
    items.push(labelled("solver", solver));
    const threshold = element("input");
    threshold.type = "number";
    threshold.step = "any";
    threshold.min = "0";
    threshold.style.width = "5em";
    threshold.value = Number.isFinite(settings.signal_threshold) ? String(settings.signal_threshold) : "";
    threshold.title = "Minimum included echo magnitude, in signal units; empty or 0 excludes nothing";
    threshold.addEventListener("change", () => {
      const value = threshold.value === "" ? null : Number(threshold.value);
      sendCurveFit(v, "option", { name: "signal_threshold", value });
    });
    items.push(labelled("min signal", threshold));
  }
  const test = button("Test fit", "Fit only the selected voxel with these settings");
  const run = button(
    settings.fitted ? "Fit again" : "Run fit",
    `Fit all voxels; the map (${settings.result_unit}) becomes the overlay "quantitative_fit"`,
  );
  run.classList.add("hm-csi-primary");
  test.addEventListener("click", () => {
    test.disabled = true;
    message.textContent = "Fitting the selected voxel ...";
    sendCurveFit(v, "test");
  });
  run.addEventListener("click", () => {
    run.disabled = true;
    message.textContent = "Fitting all voxels ...";
    sendCurveFit(v, "run");
  });
  items.push(test, run);
  v.curveFitResultHolder = element("div", "hm-csi-fit-results-holder");
  v.curveFitResultHolder.append(curveFitResultTable(v));
  // The result table comes first, so clicking through voxels shows their
  // fitted values without scrolling past the settings.
  return [
    v.curveFitResultHolder,
    settingsTable([
      ["Curve fit", "run", items],
      ["History", "run", fitHistoryItems(v, settings, sendCurveFit)],
      ["Save", "run", saveFitItems(v, "quantitative_fit", settings.fitted)],
    ]),
    messageRow,
  ];
}

// The result table follows the selected voxel without rebuilding the tool.
function onCurveFitTable(v) {
  if (!v.curveFitResultHolder) return;
  v.curveFitResultHolder.replaceChildren(curveFitResultTable(v));
}

function onCurveFitTool(v) {
  buildGroups(v, ["tool", "quantitative_fit"]);
  showChosenTool(v);
}
