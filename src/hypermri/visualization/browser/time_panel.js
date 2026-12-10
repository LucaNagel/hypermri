// Time panel: how the selected voxel changes along repetitions (or another
// dimension, `view.time.dim`), and optionally the mean inside a mask.
//
// Each point is the mean of the displayed curve (a spectrum, or for example
// the echoes) over a range of the curve axis (dragged in the curve panel), or
// its value at the selected curve point.
// Python computes these means for every voxel and sends them in
// `_time_block` ([row][column][time], float32); the voxel curve therefore
// changes without asking Python. A red line marks the shown repetition;
// clicking a point shows that repetition in the map and spectrum.
//
// With fit results along the time axis, every line fitted at the selected
// voxel (`_fit_time_course`, computed by Python) is drawn in the line's
// colour: its FID amplitude on its own axis on the right, as that scale
// differs from the spectrum's, or ("fit over time" = peak height) its height
// in the spectrum on the left axis, so data and fits share one scale.
//
// The panel is hidden when there is no time course (a single repetition, or
// an image without curve panel).

function timeTitle(v) {
  const course = v.timeCourse;
  const [first, last] = course.range_values.map(formatPosition);
  const unit = v.view.curve_label;
  return course.follows_point
    ? `at ${first} ${unit}`
    : `mean over ${first} to ${last} ${unit}`;
}

function drawTimePanel(v) {
  const panel = v.panels.time;
  if (!panel) return;
  const time = v.view.time;
  const course = v.timeCourse;
  const shown = panelShown(v, "time");
  panel.style.display = shown ? "" : "none";
  if (!shown) return;
  const view = v.view;
  const { row, column } = v.selection;
  const voxelName = view.single_voxel
    ? "single voxel"
    : `${view.row_dim} ${view.row_indices[row]}, ${view.column_dim} ${view.column_indices[column]}`;
  const traces = [
    {
      type: "scatter",
      mode: "lines+markers",
      x: time.x,
      y: timeValues(v, row, column),
      name: voxelName,
      line: { width: 1.3, color: "#1f77b4" },
      marker: { size: 5 },
      hovertemplate: `%{x:.4g} ${time.label}<br>%{y:.4g}<extra>voxel</extra>`,
    },
  ];
  if (course.mask_y) {
    traces.push({
      type: "scatter",
      mode: "lines+markers",
      x: time.x,
      y: course.mask_y,
      name: `mask ${course.mask}`,
      line: { width: 1.6, color: course.mask_color },
      marker: { size: 5 },
      hovertemplate: `%{x:.4g} ${time.label}<br>%{y:.4g}<extra>${course.mask}</extra>`,
    });
  }
  const amplitudes = fitAmplitudeTraces(v, row, column);
  traces.push(...amplitudes);
  // FID amplitudes have their own scale on a right axis; peak heights are
  // spectrum values and share the left axis with the data.
  const rightAxis = amplitudes.some((trace) => trace.yaxis === "y2");
  if (!v.model.get("_display").show_tooltips) hideHoverLabels(traces);
  const position = time.x[time.index];
  const { xaxis, yaxis, yaxis2 } = timeAxes(v, traces);
  // The legend above the plot wraps with the fitted lines; the top margin
  // grows by a row for about every three entries so it stays below the title.
  const legendRows = Math.max(1, Math.ceil(traces.length / 3));
  v.Plotly.react(
    panel,
    traces,
    {
      title: {
        text: timeTitle(v),
        font: { size: 13 },
        yref: "container",
        y: 1,
        yanchor: "top",
        pad: { t: 6 },
      },
      margin: { l: 60, r: rightAxis ? 60 : 10, t: 12 + 20 * legendRows, b: 42 },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: textColour(v), size: 11 },
      hovermode: "closest",
      showlegend: true,
      legend: { orientation: "h", x: 0, y: 1.0, yanchor: "bottom", bgcolor: "rgba(0,0,0,0)" },
      xaxis: { title: { text: time.label }, showgrid: showGrid(v), ...xaxis },
      yaxis: {
        title: { text: view.value_label },
        zeroline: false,
        showgrid: showGrid(v),
        ...yaxis,
      },
      // Plotly fails on a layout key that holds undefined, so the axis
      // is added only with FID amplitudes.
      ...(rightAxis
        ? {
            yaxis2: {
              title: { text: "fitted amplitude [a.u.]" },
              overlaying: "y",
              side: "right",
              zeroline: false,
              // Magnitudes: the axis starts at zero.
              rangemode: "tozero",
              tickmode: "auto",
              showgrid: false,
              ...yaxis2,
            },
          }
        : {}),
      shapes: [
        {
          type: "line",
          xref: "x",
          yref: "paper",
          x0: position,
          x1: position,
          y0: 0,
          y1: 1,
          line: { color: "#d62728", width: 1.5 },
        },
      ],
      uirevision: `time ${JSON.stringify(timeWindow(v))}`,
    },
    { displaylogo: false, responsive: true },
  );
}

// The shown index window [first, last] along the time axis ("limit [reps]",
// ScanView.set_time_course_window), clamped to the axis, or null.
function timeWindow(v) {
  const window = v.model.get("_curve_axes").time_window;
  const time = v.view.time;
  if (!window || !time) return null;
  const last = time.x.length - 1;
  const [first, end] = [Math.min(...window), Math.max(...window)].map((i) =>
    Math.min(Math.max(i, 0), last),
  );
  return first < end ? [first, end] : null;
}

// x and y axis settings of the time panel: the whole axis, or the window
// with both y axes fitted to the curves inside it (amplitudes from zero).
function timeAxes(v, traces) {
  const window = timeWindow(v);
  if (!window) return { xaxis: { autorange: true }, yaxis: { autorange: true }, yaxis2: { autorange: true } };
  const x = v.view.time.x;
  const range = [Math.min(x[window[0]], x[window[1]]), Math.max(x[window[0]], x[window[1]])];
  const fitted = (rangeY) => (rangeY && rangeY[0] < rangeY[1] ? { range: rangeY, autorange: false } : { autorange: true });
  const left = windowCurveRange(traces.filter((t) => t.yaxis !== "y2"), range);
  let right = windowCurveRange(traces.filter((t) => t.yaxis === "y2"), range);
  if (right) right = [Math.min(0, right[0]), right[1]];
  return { xaxis: { range, autorange: false }, yaxis: fitted(left), yaxis2: fitted(right) };
}

// Fitted lines of the selected voxel: FID amplitudes on the right axis, or
// peak heights in the spectrum on the left axis with the data, so data and
// fit share one scale; none while Python still computes them for a newly
// selected voxel.
function fitAmplitudeTraces(v, row, column) {
  const course = v.fitTimeCourse;
  const time = v.view.time;
  if (!course.lines || course.row !== row || course.column !== column) return [];
  return course.lines.map((line, index) => ({
    type: "scatter",
    mode: "lines+markers",
    x: time.x,
    y: line.y,
    yaxis: course.quantity === "peak height" ? "y" : "y2",
    name: `fit ${line.name}`,
    line: { width: 1.3, color: fitLineColour(index), dash: "dot" },
    marker: { size: 4 },
    hovertemplate: `%{x:.4g} ${time.label}<br>%{y:.4g}<extra>fit ${line.name}</extra>`,
  })).concat(kineticsModelTraces(course, time));
}

// Model curves of the kinetics tool, solid in the colour of their line, on
// the axis of the fitted amplitudes they were fitted to.
function kineticsModelTraces(course, time) {
  return (course.models || []).map((model) => ({
    type: "scatter",
    mode: "lines",
    x: time.x,
    y: model.y,
    yaxis: "y2",
    name: model.name,
    line: { width: 1.6, color: fitLineColour(model.index) },
    hovertemplate: `%{x:.4g} ${time.label}<br>%{y:.4g}<extra>${model.name}</extra>`,
  }));
}

function onFitTimeCourse(v) {
  v.fitTimeCourse = v.model.get("_fit_time_course") || {};
  if (v.Plotly) drawTimePanel(v);
}

function attachTimePanelEvents(v) {
  const panel = v.panels.time;
  if (!panel) return;
  panel.on("plotly_click", (event) => {
    const time = v.view.time;
    if (!time) return;
    const indices = { ...v.model.get("_controls").indices, [time.dim]: event.points[0].pointIndex };
    sendControls(v, { indices });
    v.el.focus({ preventScroll: true });
  });
}

// Python sent new time courses (new range, mask or mask edit).
function onTimeCourse(v) {
  readTimeCourse(v);
  buildGroups(v, ["time_course", "panels"]);
  if (v.Plotly) draw(v, { image: false });
}
