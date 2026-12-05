// Start of an HTML snapshot (ScanView.to_html): a stand-in for the widget
// model that serves the values saved from Python and keeps the browser's own
// changes (voxel, curve position, colour range) on the page. Nothing is sent
// anywhere. A chosen anatomy slice or index of a saved slider is answered
// from the values Python saved for every combination of them
// (_saved_choices). With the curves behind the time course (_time_curves),
// the time course of a clicked spectral point or a chosen range is computed
// here as Python would. This file is appended to the viewer parts only in a
// snapshot.

function decodeBytes(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

function decodeValue(value) {
  return value && typeof value === "object" && "base64" in value ? decodeBytes(value.base64) : value;
}

// A saved value as the widget sent it: binary buffers as bytes and the
// float32 lists of _compact in snapshot.py as numbers, NaN as null.
function decodeSaved(value) {
  if (Array.isArray(value)) return value.map(decodeSaved);
  if (!value || typeof value !== "object") return value;
  if ("base64" in value) return decodeBytes(value.base64);
  if ("float32" in value) {
    const floats = new Float32Array(decodeBytes(value.float32).buffer);
    return Array.from(floats, (number) => (Number.isNaN(number) ? null : number));
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, decodeSaved(item)]));
}

// The value of one trait of a saved choice: a position in `values`, or for a
// dictionary one position per key, so parts shared by choices are stored once.
function savedTrait(saved, reference) {
  if (typeof reference === "number") return decodeSaved(saved.values[reference]);
  return Object.fromEntries(
    Object.entries(reference).map(([key, position]) => [key, decodeSaved(saved.values[position])])
  );
}

// The time course of every voxel for the spectral range `range` ([first,
// last] curve indices) or, when null, the selected spectral point: the mean
// of the time curves (float32, [row][column][curve][time]) over the range,
// as curve_range_mean does in Python. Returns the new _time_block and
// _time_course.
function localTimeCourse(values, range) {
  const bytes = values._time_curves;
  const curves = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const [rows, columns, nCurve] = values._view.shape;
  const nTime = curves.length / (rows * columns * nCurve);
  const clip = (index) => Math.min(Math.max(index, 0), nCurve - 1);
  const [first, last] = range ?? [values.selection.curve_index, values.selection.curve_index].map(clip);
  const means = new Float32Array(rows * columns * nTime);
  for (let voxel = 0; voxel < rows * columns; voxel += 1) {
    for (let time = 0; time < nTime; time += 1) {
      let sum = 0;
      for (let k = first; k <= last; k += 1) sum += curves[(voxel * nCurve + k) * nTime + time];
      means[voxel * nTime + time] = sum / (last - first + 1);
    }
  }
  const x = values._view.curve_x;
  return {
    block: new Uint8Array(means.buffer),
    course: {
      ...values._time_course,
      range: [first, last],
      range_values: [x[first], x[last]],
      follows_point: range === null,
    },
  };
}

// Curve indices [first, last] nearest to two positions on the curve axis,
// as ScanView.set_time_course_range finds them.
function curveRange(values, limits) {
  const x = values._view.curve_x;
  const nearest = (value) =>
    x.reduce((best, position, index) => (Math.abs(position - value) < Math.abs(x[best] - value) ? index : best), 0);
  return limits.map(nearest).sort((a, b) => a - b);
}

function snapshotModel(state) {
  const values = {};
  for (const [name, value] of Object.entries(state)) values[name] = decodeValue(value);
  const listeners = new Map();
  const change = (name, value) => {
    values[name] = value;
    for (const listener of [...(listeners.get(`change:${name}`) ?? [])]) listener();
  };
  // The saved values of the choice the controls ask for; _view goes last
  // because its listener reads the other values to draw the new plane.
  const showSavedChoice = (controls) => {
    const saved = values._saved_choices;
    const wanted = (choice) =>
      (!saved.anatomy || choice.anatomy === (controls.anatomy?.slice ?? null)) &&
      saved.dims.every((dim) => choice.indices[dim] === controls.indices?.[dim]);
    const choice = saved.choices.find(wanted);
    if (!choice) return;
    const names = Object.keys(choice.traits).sort((a, b) => (a === "_view") - (b === "_view"));
    for (const name of names) change(name, savedTrait(saved, choice.traits[name]));
    showTimeCourse();
  };
  // The spectral range the time course shows; null follows the selected
  // spectral point.
  const savedCourse = values._time_course ?? {};
  let timeRange = savedCourse.follows_point === false ? savedCourse.range : null;
  const showTimeCourse = () => {
    if (!values._time_curves || !values._time_course?.range) return;
    const { block, course } = localTimeCourse(values, timeRange);
    values._time_block = block;
    change("_time_course", course);
  };
  return {
    get: (name) => values[name],
    set(name, value) {
      if (name === "_controls" && values._saved_choices) {
        showSavedChoice(value);
        return;
      }
      const moved = name === "selection" && value.curve_index !== values.selection?.curve_index;
      change(name, value);
      if (moved && timeRange === null) showTimeCourse();
    },
    save_changes() {},
    // A new spectral range for the time course, or null to follow the
    // point, is answered here when the time curves are saved.
    send(message) {
      if (message?.type !== "time_course" || !("range" in message) || !values._time_curves) return;
      timeRange = message.range ? curveRange(values, message.range) : null;
      showTimeCourse();
    },
    on(name, listener) {
      if (!listeners.has(name)) listeners.set(name, new Set());
      listeners.get(name).add(listener);
    },
    off(name, listener) {
      listeners.get(name)?.delete(listener);
    },
  };
}

render({
  model: snapshotModel(JSON.parse(document.getElementById("hypermri-state").textContent)),
  el: document.getElementById("hypermri-view"),
});
