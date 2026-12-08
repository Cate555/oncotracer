// Native disclosures stay usable when JavaScript is disabled.
for (const group of document.querySelectorAll(".bm-options")) {
  const panels = Array.from(group.querySelectorAll("details"));
  if (!panels.length) continue;

  const label = document.createElement("label");
  label.className = "bm-picker";
  label.append("Method");
  const select = document.createElement("select");
  select.setAttribute("aria-label", "Method for " + group.dataset.benchmark);
  panels.forEach((panel, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = panel.querySelector("summary").textContent;
    option.selected = panel.open;
    select.append(option);
  });
  label.append(select);
  group.prepend(label);

  const update = () => {
    panels.forEach((panel, index) => {
      panel.hidden = index !== select.selectedIndex;
      panel.open = !panel.hidden;
    });
  };
  select.addEventListener("change", update);
  group.classList.add("bm-enhanced");
  update();
}
