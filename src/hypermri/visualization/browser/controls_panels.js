// Control group "panels": one checkbox per panel the shown data offer, to
// show or hide that panel. The hidden panels are the synchronised trait
// `hidden_panels`, so Python (view.hidden_panels = ["time"]) and the
// checkboxes change the same list. The group appears only when at least two
// panels are offered; a hidden panel keeps its data and is drawn again when
// its box is ticked.

const PANEL_LABELS = { image: "image", curve: "curve", time: "time course" };

// Whether the shown data give panel `name` something to draw: no image for
// a single voxel without anatomy, no curve for an image only, no time
// course for a single repetition.
function panelOffered(v, name) {
  if (!v.panels[name]) return false;
  if (name === "image") return !v.view.single_voxel || Boolean(v.view.outline?.kind);
  if (name === "curve") return v.view.curve_dim !== null;
  if (name === "time") return Boolean(v.view.time && v.timeCourse?.range);
  return true;
}

function panelShown(v, name) {
  return panelOffered(v, name) && !(v.model.get("hidden_panels") || []).includes(name);
}

function panelControls(v) {
  const offered = v.layout.panels.filter((name) => panelOffered(v, name));
  if (offered.length < 2) return [];
  const hidden = v.model.get("hidden_panels") || [];
  const head = element("span", "hm-csi-panel-head");
  head.append(element("span", "hm-csi-control-label", "show"));
  for (const name of offered) {
    const box = element("input");
    box.type = "checkbox";
    box.checked = !hidden.includes(name);
    box.title = `Show or hide the ${PANEL_LABELS[name]} panel (ScanView.hidden_panels)`;
    box.addEventListener("change", () => {
      const others = (v.model.get("hidden_panels") || []).filter((other) => other !== name);
      v.model.set("hidden_panels", box.checked ? others : [...others, name]);
      v.model.save_changes();
    });
    head.append(labelled(PANEL_LABELS[name], box));
  }
  return [head];
}

function onHiddenPanels(v) {
  buildGroups(v, ["panels"]);
  if (v.Plotly) draw(v);
}
