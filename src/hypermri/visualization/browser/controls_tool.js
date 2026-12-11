// Control group "tool": a menu that chooses which tool (plugin) shows its
// inputs. The tools are the control groups listed under `tools` in the
// layout (TOOLS in layout.py). Their inputs sit right after this menu and
// only the chosen one is visible. The choice is the synchronised `tool`
// trait (ScanView.tool), "" for none.

// Tools with nothing to offer for the shown data are left out of the menu:
// the mask tool of a view whose linked neighbour holds its inputs, and the
// spectral fit tool for data that are neither spectra nor multi-echo data (choosing
// it on echoes shows them as spectrum) and the curve fit for a curve axis
// without a model (b-values, echoes, inversion times), IDEAL unless the
// curve axis is the echoes (multi-echo data shown as spectrum list both;
// choosing one shows the echoes as curve again), the kinetics unless the spectral fit tool fitted pyruvate
// and lactate over the repetitions, and the signal decay outside plot_signal_decay.
function availableTools(v) {
  const offered = {
    masks: !v.view.single_voxel && v.model.get("_mask_tool_shown"),
    spectral_fit: Boolean(v.model.get("_fit_tool")?.offered),
    quantitative_fit: Boolean(v.model.get("_curve_fit_tool")?.offered),
    ideal: Boolean(v.model.get("_ideal_tool")?.offered),
    kinetics: Boolean(v.model.get("_kinetics_tool")?.offered),
    signal_decay: Boolean(v.model.get("_signal_decay_tool")?.offered),
  };
  return v.layout.tools.filter((name) => offered[name] ?? true);
}

// Names shown in the menu. The curve fit is named after the model of the
// curve axis ("T2 fit" for echoes); tools without an entry show their name.
const TOOL_LABELS = {
  spectral_fit: "spectral fit",
  quantitative_fit: "T1 / T2 / ADC fit",
  ideal: "IDEAL",
  kinetics: "kinetics (kPL)",
  signal_decay: "signal decay",
};

function toolLabel(v, name) {
  const model = name === "quantitative_fit" ? v.model.get("_curve_fit_tool")?.model : "";
  if (model) return `${model.toUpperCase()} fit`;
  return TOOL_LABELS[name] ?? name;
}

// Step-by-step instructions of a tool, shown above its inputs while the
// "Tutorial" box is ticked. Tools without an entry offer no tutorial.
const TOOL_TUTORIALS = {
  masks: [
    'Type a name and pick a colour under "new", then click "Add".',
    'Choose "polygon" or "freehand" under "draw".',
    'Polygon: click the corners on the map. Backspace removes the last corner, Esc starts again.',
    "Freehand: hold the mouse button and draw the outline; it is stored when you let go.",
    'To remove part of the mask, switch "mode" to "erase" and draw over it. Switch back to "add" to add.',
    "Change the slice and draw on the next one. An unfinished polygon is stored first.",
    'Click "Finish ROI" (or press Enter) to store the polygon and stop drawing.',
    'Tick "ROI mean" to show the mean spectrum inside the mask.',
  ],
  spectral_fit: [
    "Click a voxel with strong signal on the map.",
    'Click a peak in the spectrum, then "Add at cursor" to add it as a line. Repeat for every peak.',
    'Check the line table: rename lines, correct the start frequencies, remove wrong lines with "×".',
    'New lines start with the "Defaults for new lines" (search range, T2* limits).',
    'Choose the lineshape and click "Run fit" to fit all voxels.',
    'Look at the fitted curve in the spectrum; the result table at the top shows the values of the selected voxel.',
  ],
  kinetics: [
    'Fit the spectra with the spectral fit tool first and name the lines like "pyruvate" and "lactate" (or "pyr", "lac"). The tool appears when that fit has more than one repetition.',
    'Check under "Lines" which fitted lines are used as pyruvate and lactate.',
    'Model "measured pyruvate" (default): the measured pyruvate curve is the input that feeds lactate, so no shape of the bolus is assumed and the fit can start at the first frame, also before the pyruvate maximum. It fits kPL and the lactate T1.',
    'Model "two site": both curves are modelled, from the pyruvate maximum on; earlier frames (inflow) are left out. It also fits the pyruvate T1 and, with "kLP", the conversion back from lactate to pyruvate. It needs a clean pyruvate curve after the maximum.',
    'Check the flip angles: empty fields use the flip angle of the scan. Every excitation uses up signal, so a wrong flip angle biases T1 and kPL.',
    'Optional: enter a fixed lactate T1 (with noisy data kPL and T1 are hard to separate), the start time of the fit, or the frame interval when the data have no time axis.',
    'Click "Run kinetics". The overlay "kinetics" shows the kPL map, the table at the top the values of the selected voxel, and the time panel the model curve over the fitted amplitudes.',
  ],
};

function toolControls(v) {
  const tools = availableTools(v);
  if (!tools.length) return [];
  const chosen = v.model.get("tool");
  const choice = select(
    [["none", ""], ...tools.map((name) => [toolLabel(v, name), name])],
    tools.includes(chosen) ? chosen : "",
  );
  choice.title = "Show the inputs of one tool";
  choice.addEventListener("change", () => {
    v.model.set("tool", choice.value);
    v.model.save_changes();
  });
  const steps = tools.includes(chosen) ? TOOL_TUTORIALS[chosen] : undefined;
  if (!steps) return [labelled("tool", choice)];
  const box = element("input");
  box.type = "checkbox";
  box.checked = v.showTutorial;
  box.title = "Show step by step how to use this tool";
  const tutorial = element("ol", "hm-csi-tutorial");
  for (const step of steps) tutorial.append(element("li", "", step));
  tutorial.hidden = !box.checked;
  box.addEventListener("change", () => {
    v.showTutorial = box.checked;
    tutorial.hidden = !box.checked;
  });
  const label = labelled("Tutorial", box);
  label.classList.add("hm-csi-tutorial-toggle");
  return [labelled("tool", choice), label, tutorial];
}

// Show only the chosen tool's inputs. Leaving the masks stops drawing.
// While a tool is open, the controls after it (show parameters) start a new
// line below its inputs.
function showChosenTool(v) {
  const chosen = v.model.get("tool");
  v.groups.tool?.parentElement?.classList.toggle("hm-csi-tool-open", Boolean(chosen));
  for (const name of v.layout.tools) {
    if (v.groups[name]) v.groups[name].hidden = name !== chosen;
  }
  if (chosen !== "masks" && v.tool !== "off") {
    v.tool = "off";
    v.pending = [];
    buildMaskControls(v);
    if (v.Plotly) draw(v, { curve: false });
  }
  // The search ranges of the fit lines show only while the spectral fit tool is open.
  if (v.Plotly) drawCurvePanel(v);
}

function onTool(v) {
  buildGroups(v, ["tool"]);
  showChosenTool(v);
}
