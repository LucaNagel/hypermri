// Control group "kinetics": fit the pyruvate-to-lactate conversion rate kPL
// to the fitted amplitudes of the spectral fit tool, offered when that fit has a
// pyruvate and a lactate line over more than one repetition. The user may
// choose other lines, the model, the flip angles (empty: the scan's), a
// fixed lactate T1, the fit start and the frame interval (empty: the time
// axis). After the run, the overlay "kinetics" holds the kPL and T1 maps,
// the time panel shows the model curves next to the fitted amplitudes, and
// the result table shows the values of the selected voxel (`_kinetics_table`,
// from Python's kinetics_table). The row "History" has one button per run;
// a click shows that run again with its settings and its spectral fit.
//
// Python owns the settings and checks them (`_kinetics_tool`, see
// hypermri.visualization.kinetics_tool). Every input goes to Python as a
// `{type: "kinetics"}` message; Python answers with a new `_kinetics_tool`.

function sendKinetics(v, action, content = {}) {
  v.model.send({ type: "kinetics", action, ...content });
}

// A number input as text: empty leaves the value to the fit or the data.
function kineticsNumber(value, placeholder, title, onChange) {
  return idealText(value == null ? "" : String(value), 5, placeholder, title, onChange);
}

// A value with its standard error, four significant digits each.
function kineticsValue(column) {
  if (column.value == null) return "–";
  const value = String(Number(column.value.toPrecision(4)));
  return column.error == null ? value : `${value} ± ${Number(column.error.toPrecision(2))}`;
}

const KINETICS_STATUS_TEXT = {
  success: "fitted",
  failed: "fit failed",
  too_few_frames: "too few frames after the start",
  non_finite: "curve has missing values",
};

// Table of the selected voxel: one row with every fitted value; a lactate
// T1 that was entered is grey ("fixed"), as in the spectral fit table.
function kineticsResultTable(v) {
  const result = v.model.get("_kinetics_table") || {};
  const columns = result.columns || [];
  if (!columns.length) {
    return element("span", "hm-csi-mask-info", "Run kinetics to see the values of the selected voxel.");
  }
  const table = element("table", "hm-csi-fit-table hm-csi-fit-results");
  const head = element("tr");
  head.append(element("th", "", "voxel"));
  for (const column of columns) head.append(element("th", "", column.label));
  table.append(head);
  const line = element("tr");
  const status = result.fit_status;
  const statusCell = element("td", status === "success" ? "" : "hm-csi-kinetics-failed",
    KINETICS_STATUS_TEXT[status] || status);
  line.append(statusCell);
  for (const column of columns) line.append(resultCell(kineticsValue(column), column.status));
  table.append(line);
  const box = element("div", "hm-csi-fit-results-box");
  box.append(table);
  return box;
}

// The result table follows the selected voxel without rebuilding the tool.
function onKineticsTable(v) {
  if (!v.kineticsResultHolder) return;
  v.kineticsResultHolder.replaceChildren(kineticsResultTable(v));
}

function kineticsControls(v) {
  const settings = v.model.get("_kinetics_tool") || {};
  if (!settings.offered) return [];
  const message = element("span", "hm-csi-mask-info", settings.message || "");
  const messageRow = element("div", "hm-csi-tool-row");
  messageRow.append(message);
  const option = (name) => (value) => sendKinetics(v, "option", { name, value });
  const lineChoice = (name, value, title) => {
    const choice = select(settings.lines, value);
    choice.title = title;
    choice.addEventListener("change", () => option(name)(choice.value));
    return choice;
  };

  const pyruvate = lineChoice("pyruvate_name", settings.pyruvate_name, "Line of the spectral fit used as pyruvate");
  const lactate = lineChoice("lactate_name", settings.lactate_name, "Line of the spectral fit used as lactate");
  const model = select(
    [["measured pyruvate", "measured_pyruvate"], ["two site", "two_site"]],
    settings.model,
  );
  model.title =
    "measured pyruvate: the measured pyruvate curve drives lactate (no bolus shape needed); " +
    "two site: both curves are modelled from the pyruvate maximum on";
  model.addEventListener("change", () => option("model")(model.value));
  const reverse = fitCheckbox(
    settings.reverse_conversion, "Also fit the lactate-to-pyruvate rate kLP (two site only)",
    option("reverse_conversion"),
  );
  reverse.disabled = settings.model !== "two_site";
  const scanAngle = settings.scan_flip_angle_deg;
  const anglePlaceholder = scanAngle == null ? "needed" : `${Number(scanAngle.toPrecision(4))} (scan)`;
  const pyruvateAngle = kineticsNumber(
    settings.pyruvate_flip_angle_deg, anglePlaceholder,
    "Pyruvate flip angle in degrees; empty takes the flip angle of the scan",
    option("pyruvate_flip_angle_deg"),
  );
  const lactateAngle = kineticsNumber(
    settings.lactate_flip_angle_deg, anglePlaceholder,
    "Lactate flip angle in degrees; empty takes the flip angle of the scan",
    option("lactate_flip_angle_deg"),
  );
  const t1 = kineticsNumber(
    settings.t1_lactate_s, "fitted", "Fixed lactate T1 in s; empty fits it", option("t1_lactate_s"),
  );
  const start = kineticsNumber(
    settings.start_time_s, "auto",
    "Time in s of the first fitted frame; empty starts at the first frame (two site: at the pyruvate maximum)",
    option("start_time_s"),
  );
  const interval = kineticsNumber(
    settings.frame_interval_s, settings.axis_has_time ? "time axis" : "needed",
    "Time between two repetitions in s; empty takes the time axis of the data",
    option("frame_interval_s"),
  );
  const run = button(
    settings.fitted ? "Fit again" : "Run kinetics",
    'Fit kPL to the fitted pyruvate and lactate amplitudes of every voxel; the maps become the overlay "kinetics"',
  );
  run.classList.add("hm-csi-primary");
  run.addEventListener("click", () => {
    run.disabled = true;
    message.textContent = "Fitting kPL in all voxels ...";
    sendKinetics(v, "run");
  });
  v.kineticsResultHolder = element("div", "hm-csi-fit-results-holder");
  v.kineticsResultHolder.append(kineticsResultTable(v));
  // The result table comes first, as in the curve fit, so clicking through
  // voxels shows their values without scrolling past the settings.
  return [
    v.kineticsResultHolder,
    settingsTable([
      ["Lines", "names", [labelled("pyruvate", pyruvate), labelled("lactate", lactate)]],
      ["Model", "names", [labelled("model", model), labelled("kLP", reverse)]],
      [
        "Flip angle",
        "names",
        [labelled("pyruvate °", pyruvateAngle), labelled("lactate °", lactateAngle)],
      ],
      [
        "Fit",
        "run",
        [labelled("T1 lactate s", t1), labelled("start s", start), labelled("frame interval s", interval), run],
      ],
      ["History", "run", fitHistoryItems(v, settings, sendKinetics)],
    ]),
    messageRow,
  ];
}

function onKineticsTool(v) {
  buildGroups(v, ["tool", "kinetics"]);
  showChosenTool(v);
}
