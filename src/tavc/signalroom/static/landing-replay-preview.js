// An illustrative landing-page timeline, independent of session and replay state.
const duration = 720;
const chapters = [
  { time: 90, name: "Opening", title: "The room is with you", detail: "Continue at the current pace.", cue: "Following", cueIndex: 1 },
  { time: 270, name: "Worked example", title: "Pause and check in", detail: "Try another explanation or ask a quick question.", cue: "Confused", cueIndex: 2 },
  { time: 570, name: "Discussion", title: "The room is with you", detail: "Continue at the current pace.", cue: "Following", cueIndex: 1 },
];

function formatTime(seconds) {
  return `${Math.floor(seconds / 60).toString().padStart(2, "0")}:${(seconds % 60).toString().padStart(2, "0")}`;
}

function sampleAt(seconds) {
  const chapterIndex = seconds < 210 ? 0 : seconds < 450 ? 1 : 2;
  const variation = Math.round(Math.sin(seconds / 65) * 4);
  const engaged = [18, 12, 24][chapterIndex] + variation;
  const confused = [8, 32, 8][chapterIndex] - variation;
  const drifting = 8;
  return { chapterIndex, shares: [engaged, 100 - engaged - confused - drifting, confused, drifting] };
}

function initializeReplayPreview() {
  const preview = document.getElementById("landingReplayPreview");
  if (!preview) return;

  const bars = preview.querySelector(".replay-preview-bars");
  const range = preview.querySelector("input[type='range']");
  const output = preview.querySelector("output");
  const playhead = preview.querySelector(".replay-preview-playhead");
  const momentTime = preview.querySelector("[data-replay-preview-time]");
  const focus = preview.querySelector(".replay-preview-focus");
  const focusValue = preview.querySelector("[data-replay-preview-value]").firstChild;
  const focusCue = preview.querySelector("[data-replay-preview-cue]");
  const title = preview.querySelector("[data-replay-preview-title]");
  const detail = preview.querySelector("[data-replay-preview-detail]");
  const distribution = preview.querySelectorAll(".replay-preview-distribution dd");
  const buttons = preview.querySelectorAll(".replay-preview-chapters button");

  const fragment = document.createDocumentFragment();
  Array.from({ length: 48 }, (_, index) => sampleAt(index * 15)).forEach((sample) => {
    const bar = document.createElement("span");
    bar.className = "replay-preview-bar";
    sample.shares.forEach((share, cue) => {
      const segment = document.createElement("i");
      segment.className = `replay-preview-cue-${cue}`;
      segment.style.height = `${share}%`;
      bar.append(segment);
    });
    fragment.append(bar);
  });
  bars.replaceChildren(fragment);

  function update(seconds) {
    const sample = sampleAt(seconds);
    const chapter = chapters[sample.chapterIndex];
    const formatted = formatTime(seconds);
    range.value = String(seconds);
    range.setAttribute("aria-valuetext", `${formatted}, ${chapter.name}`);
    range.style.setProperty("--replay-progress", `${seconds / duration * 100}%`);
    playhead.style.left = `${seconds / duration * 100}%`;
    output.textContent = formatted;
    momentTime.textContent = formatted;
    focus.className = `replay-preview-focus replay-preview-cue-${chapter.cueIndex}`;
    focusValue.textContent = String(sample.shares[chapter.cueIndex]);
    focusCue.textContent = chapter.cue;
    title.textContent = chapter.title;
    detail.textContent = chapter.detail;
    distribution.forEach((value, cue) => { value.textContent = `${sample.shares[cue]}%`; });
    buttons.forEach((button, index) => { button.setAttribute("aria-pressed", String(sample.chapterIndex === index)); });
  }

  range.addEventListener("input", () => update(Number(range.value)));
  buttons.forEach((button, index) => {
    button.addEventListener("click", () => update(chapters[index].time));
  });
  update(270);
}

initializeReplayPreview();
