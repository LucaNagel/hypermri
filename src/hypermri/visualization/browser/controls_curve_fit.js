// Control group "quantitative_fit": fit a relaxation or diffusion model along the
// curve axis in all voxels. The model follows the curve axis: ADC for
// b-values, T2 for echo times, T1 for inversion times. "Test fit" fits only
// the selected voxel, to check settings such as the T2 range first. Along
// b-values the ADC model is mono- or biexponential. The fitted equation is
// shown above the ranges of its parameters and the window of samples. After the fit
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

// Number input for an optional setting: an empty field sends null, which
// Python reads as "no bound" or "open end".
function curveFitOptionalNumber(value, width, placeholder, title, onChange) {
  const input = fitNumber(value, width, title, () => {});
  input.placeholder = placeholder;
  input.addEventListener("change", () => {
    const text = input.value.trim();
    onChange(text === "" ? null : Number(text));
  });
  return input;
}

// One number setting of the tool, labelled; `optional` allows an empty field.
function curveFitOption(v, settings, name, label, title, optional = false, width = 5) {
  const send = (value) => sendCurveFit(v, "option", { name, value });
  const input = optional
    ? curveFitOptionalNumber(settings[name], width, "none", title, send)
    : fitNumber(settings[name], width, title, send);
  return labelled(label, input);
}

// The fitted equation, with the fit method as hover text, and for b-values
// the choice between the mono- and the biexponential ADC model, for echo
// times the choice of the T2 solver.
function curveFitModelItems(v, settings) {
  const items = [];
  if (settings.model === "adc" || settings.model === "adc_biexp") {
    const choice = select(
      ["monoexponential", "biexponential"],
      settings.adc_model,
    );
    choice.title = "ADC model fitted along the b-values";
    choice.addEventListener("change", () =>
      sendCurveFit(v, "option", { name: "adc_model", value: choice.value }),
    );
    items.push(labelled("ADC model", choice));
  }
  if (settings.model === "t2" || settings.model === "t1") {
    const solver = select(
      settings.model === "t1"
        ? [
            ["Grid search", "grid_search"],
            ["Golden section", "golden_section"],
          ]
        : [
            ["Least squares", "least_squares"],
            ["Golden section", "golden_section"],
          ],
      settings.solver,
    );
    solver.title =
      settings.model === "t1"
        ? "Golden section fits all voxels at once, is faster, and always fits A and B freely"
        : "Golden section fits all voxels at once and is faster";
    solver.addEventListener("change", () =>
      sendCurveFit(v, "option", { name: "solver", value: solver.value }),
    );
    items.push(labelled("solver", solver));
  }
  const formula = element("code", "hm-csi-fit-formula", settings.formula || "");
  formula.title = settings.method || "";
  items.push(formula);
  return items;
}

// Ranges of the fitted parameters of the current model.
function curveFitRangeItems(v, settings) {
  const option = (name, label, title, optional) =>
    curveFitOption(v, settings, name, label, title, optional);
  if (settings.model === "adc") {
    return [
      option("minimum_adc_mm2_per_s", "min ADC mm²/s",
        "Lower bound of the ADC; empty: no bounds unless max ADC is set (then 0)", true),
      option("maximum_adc_mm2_per_s", "max ADC mm²/s",
        "Upper bound of the ADC; empty: no upper bound. Without any bound a negative ADC is NaN", true),
    ];
  }
  if (settings.model === "adc_biexp") {
    return [
      option("minimum_adc_slow_mm2_per_s", "slow min", "Lower bound of the slow ADC in mm²/s"),
      option("maximum_adc_slow_mm2_per_s", "slow max", "Upper bound of the slow ADC in mm²/s"),
      option("minimum_adc_fast_mm2_per_s", "fast min", "Lower bound of the fast ADC in mm²/s"),
      option("maximum_adc_fast_mm2_per_s", "fast max", "Upper bound of the fast ADC in mm²/s"),
    ];
  }
  if (settings.model === "t2") {
    return [
      option("minimum_t2_ms", "min T2 ms",
        "Lower bound of the fitted T2; empty: T2 only stays positive", true),
      option("maximum_t2_ms", "max T2 ms",
        "Upper bound of the fitted T2; a voxel at the bound decays more slowly than it allows"),
    ];
  }
  const baseline = fitCheckbox(
    settings.fit_baseline,
    settings.solver === "golden_section"
      ? "Golden section always fits a constant offset B besides the amplitude A; this has no effect for it"
      : "Fit a constant offset B besides the amplitude A",
    (value) => sendCurveFit(v, "option", { name: "fit_baseline", value }),
  );
  return [
    option("minimum_t1_ms", "min T1 ms", "Smallest T1 of the search grid"),
    option("maximum_t1_ms", "max T1 ms", "Largest T1 of the search grid"),
    option("t1_steps", "steps", "Number of evenly spaced T1 values of the search grid"),
    labelled("baseline", baseline),
  ];
}

// Which samples the fit uses: a window along the curve axis and the signal
// threshold (default 0 for ADC and T2, every sample for T1).
function curveFitSampleItems(v, settings) {
  const unit = settings.axis_unit;
  const end = (name, label, title) =>
    labelled(
      label,
      curveFitOptionalNumber(settings[name], 5, "all", title, (value) =>
        sendCurveFit(v, "option", { name, value }),
      ),
    );
  return [
    end("axis_minimum", `from ${unit}`, `Leave out samples below this axis value (${unit}); empty: from the first`),
    end("axis_maximum", `to ${unit}`, `Leave out samples above this axis value (${unit}); empty: up to the last`),
    labelled(
      "threshold",
      curveFitOptionalNumber(settings.signal_threshold, 5,
        settings.model === "t1" ? "none" : "0",
        "Leave out samples whose magnitude is at or below this value (signal units)",
        (value) => sendCurveFit(v, "option", { name: "signal_threshold", value })),
    ),
  ];
}

function curveFitControls(v) {
  const settings = v.model.get("_curve_fit_tool") || {};
  if (!settings.offered) return [];
  const message = element("span", "hm-csi-mask-info", settings.message || "");
  const messageRow = element("div", "hm-csi-tool-row");
  messageRow.append(message);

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
  const items = [
    element("span", "hm-csi-control-label", `${settings.label}, axis in ${settings.axis_unit}`),
    test,
    run,
  ];
  v.curveFitResultHolder = element("div", "hm-csi-fit-results-holder");
  v.curveFitResultHolder.append(curveFitResultTable(v));
  // The result table comes first, so clicking through voxels shows their
  // fitted values without scrolling past the settings.
  return [
    v.curveFitResultHolder,
    settingsTable([
      ["Model", "run", curveFitModelItems(v, settings)],
      ["Ranges", "options", curveFitRangeItems(v, settings)],
      ["Samples", "options", curveFitSampleItems(v, settings)],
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
