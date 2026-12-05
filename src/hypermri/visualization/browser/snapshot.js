// Start of an HTML snapshot (ScanView.to_html): a stand-in for the widget
// model that serves the values saved from Python and keeps the browser's own
// changes (voxel, curve position, colour range) on the page. Nothing is sent
// anywhere. A chosen anatomy slice or index of a saved slider is answered
// from the values Python saved for every combination of them
// (_saved_choices). This file is appended to the viewer parts only in a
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
  };
  return {
    get: (name) => values[name],
    set(name, value) {
      if (name === "_controls" && values._saved_choices) {
        showSavedChoice(value);
        return;
      }
      change(name, value);
    },
    save_changes() {},
    send() {},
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
