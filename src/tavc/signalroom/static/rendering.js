export const STATE_META = Object.freeze({
  highly_engaged: Object.freeze({ label: "Highly engaged", short: "Highly engaged", color: "#79b8ff", category: "following" }),
  engaged: Object.freeze({ label: "Following", short: "Following", color: "#8aebcf", category: "following" }),
  confused: Object.freeze({ label: "May be confused", short: "Confused", color: "#f1bd72", category: "confused" }),
  low_re_engage: Object.freeze({ label: "Attention may be drifting", short: "Drifting", color: "#f18d83", category: "drift" }),
  unclear: Object.freeze({ label: "Not enough evidence", short: "Waiting", color: "#a3b1bb", category: "unknown" }),
});

export const REPORT_CHART_INSET = Object.freeze({
  left: 54,
  right: 12,
  top: 20,
  bottom: 38,
});

export function stateMeta(state) {
  return STATE_META[state] || STATE_META.unclear;
}

export function buildLandingPreview(container) {
  const samples = [
    { id: "sample-a", cue: "following", label: "Following" },
    { id: "sample-b", cue: "highly-engaged", label: "Highly engaged" },
    { id: "sample-c", cue: "following", label: "Following" },
    { id: "sample-d", cue: "following", label: "Following" },
    { id: "sample-e", cue: "confused", label: "Confused" },
    { id: "sample-f", cue: "drifting", label: "Drifting" },
  ];
  const fragment = document.createDocumentFragment();
  samples.forEach(({ id, cue, label }, index) => {
    const tile = document.createElement("div");
    tile.className = "sample-tile";
    tile.dataset.cue = cue;
    tile.dataset.sample = id;
    const graphic = document.createElement("div");
    graphic.className = "sample-graphic";
    graphic.setAttribute("aria-hidden", "true");
    const person = document.createElement("img");
    person.className = "sample-person";
    person.src = `/static/assets/participant-${String(index + 1).padStart(2, "0")}.svg`;
    person.alt = "";
    person.width = 160;
    person.height = 144;
    person.loading = "lazy";
    person.decoding = "async";
    graphic.append(person);
    const caption = document.createElement("div");
    caption.className = "sample-tile-caption";
    const accessibleNumber = document.createElement("span");
    accessibleNumber.className = "sr-only";
    accessibleNumber.textContent = `Example ${index + 1}: `;
    caption.append(accessibleNumber, document.createTextNode(label));
    tile.append(graphic, caption);
    fragment.append(tile);
  });
  container.replaceChildren(fragment);
}

export function drawGallery(canvas, options) {
  const { source, crop, people, expectedParticipants, demo } = options;
  const rect = resizeCanvas(canvas);
  const context = canvas.getContext("2d");
  if (!context) return;
  const scale = canvas.width / rect.width;
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.clearRect(0, 0, rect.width, rect.height);
  context.fillStyle = "#080d12";
  context.fillRect(0, 0, rect.width, rect.height);

  if (demo) {
    drawDemoTiles(context, rect.width, rect.height, people, expectedParticipants);
    return;
  }
  if (!source || source.readyState < 2 || !source.videoWidth) return;
  const sourceCrop = crop || { x: 0, y: 0, width: 1, height: 1 };
  const sourceAspect = (source.videoWidth * sourceCrop.width) / (source.videoHeight * sourceCrop.height);
  const target = containRect(rect.width, rect.height, sourceAspect);
  context.drawImage(
    source,
    source.videoWidth * sourceCrop.x,
    source.videoHeight * sourceCrop.y,
    source.videoWidth * sourceCrop.width,
    source.videoHeight * sourceCrop.height,
    target.x,
    target.y,
    target.width,
    target.height,
  );
  drawDetectedTiles(context, target, people);
}

export function renderParticipantList(container, people) {
  const fragment = document.createDocumentFragment();
  people.forEach((person) => {
    const meta = stateMeta(person.feedback_3class);
    const row = document.createElement("div");
    row.className = "participant-row";
    const copy = document.createElement("div");
    const state = document.createElement("strong");
    state.textContent = meta.short;
    const context = document.createElement("small");
    context.textContent = person.visible_now === false ? "Recent cue · reacquiring" : "Visible cue";
    copy.append(state, context);
    const confidence = document.createElement("span");
    confidence.className = "participant-confidence";
    confidence.textContent = `${Math.round(Number(person.confidence || 0) * 100)}%`;
    confidence.title = "Model confidence";
    row.append(copy, confidence);
    fragment.append(row);
  });
  if (!people.length) {
    const empty = document.createElement("p");
    empty.className = "participant-row participant-empty";
    empty.textContent = "Waiting for a visible face.";
    fragment.append(empty);
  }
  container.replaceChildren(fragment);
}

export function replayDisplayBox(person, analysisCrop) {
  const crop = {
    x: clamp(Number(analysisCrop?.x ?? 0), 0, 1),
    y: clamp(Number(analysisCrop?.y ?? 0), 0, 1),
    width: clamp(Number(analysisCrop?.width ?? 1), 0, 1),
    height: clamp(Number(analysisCrop?.height ?? 1), 0, 1),
  };
  const values = [
    person?.bbox_left,
    person?.bbox_top,
    person?.bbox_right,
    person?.bbox_bottom,
  ].map(Number);
  if (!values.every(Number.isFinite)) return null;
  const [left, top, right, bottom] = values;
  if (right <= left || bottom <= top) return null;
  const normalized = (value) => Math.round(clamp(value, 0, 1) * 1_000_000) / 1_000_000;
  const fullLeft = normalized(crop.x + left * crop.width);
  const fullTop = normalized(crop.y + top * crop.height);
  const fullRight = Math.max(normalized(crop.x + right * crop.width), fullLeft);
  const fullBottom = Math.max(normalized(crop.y + bottom * crop.height), fullTop);
  return {
    left: fullLeft,
    top: fullTop,
    right: fullRight,
    bottom: fullBottom,
  };
}

export function replayAnalysisTime(playbackSeconds, timelineOffsetSeconds) {
  const playback = Number(playbackSeconds);
  const offset = Number(timelineOffsetSeconds);
  return Math.max(
    Number.isFinite(playback) ? playback - (Number.isFinite(offset) ? offset : 0) : 0,
    0,
  );
}

export function renderReplayOverlay(container, people, analysisCrop) {
  const fragment = document.createDocumentFragment();
  people
    .filter((person) => person.visible_now !== false)
    .forEach((person) => {
      const box = replayDisplayBox(person, analysisCrop);
      if (!box) return;
      const meta = stateMeta(person.feedback_3class);
      const cue = document.createElement("div");
      cue.className = "replay-face-cue";
      cue.dataset.placement = box.top > .18 ? "above" : "below";
      cue.dataset.align = box.left < .1 ? "left" : box.right > .9 ? "right" : "center";
      cue.dataset.state = String(person.feedback_3class || "unclear");
      cue.style.setProperty("--cue-color", meta.color);
      cue.style.left = `${box.left * 100}%`;
      cue.style.top = `${box.top * 100}%`;
      cue.style.width = `${(box.right - box.left) * 100}%`;
      cue.style.height = `${(box.bottom - box.top) * 100}%`;
      const label = document.createElement("span");
      label.className = "replay-cue-label";
      const confidence = Math.round(clamp(Number(person.confidence || 0), 0, 1) * 100);
      const stateLabel = document.createElement("span");
      stateLabel.className = "replay-cue-state";
      stateLabel.textContent = meta.short;
      const confidenceLabel = document.createElement("span");
      confidenceLabel.className = "replay-cue-confidence";
      confidenceLabel.textContent = ` \u00b7 ${confidence}%`;
      label.append(stateLabel, confidenceLabel);
      cue.append(label);
      fragment.append(cue);
    });
  container.replaceChildren(fragment);
}

export function renderReplayTimeline(container, samples, durationSeconds, onSeek) {
  const duration = Math.max(Number(durationSeconds) || 0, 0.1);
  const normalized = (Array.isArray(samples) ? samples : [])
    .map((sample) => ({
      ...(sample?.room || {}),
      captured_at: Number(sample?.captured_at),
    }))
    .filter((sample) => Number.isFinite(sample.captured_at))
    .sort((first, second) => first.captured_at - second.captured_at);
  const prepared = prepareReportTimeline(normalized);
  const boundaries = prepared.map((sample, index) => {
    const previous = prepared[index - 1];
    const next = prepared[index + 1];
    const start = previous
      ? (previous.captured_at + sample.captured_at) / 2
      : 0;
    const end = next
      ? (sample.captured_at + next.captured_at) / 2
      : duration;
    return {
      start: clamp(start, 0, duration),
      end: clamp(end, 0, duration),
      state: sample.chart_state || "unclear",
    };
  });
  const segments = boundaries.reduce((result, segment) => {
    const previous = result[result.length - 1];
    if (previous && previous.state === segment.state) {
      return [...result.slice(0, -1), { ...previous, end: segment.end }];
    }
    return [...result, segment];
  }, []);
  const fragment = document.createDocumentFragment();
  segments.forEach((segment) => {
    const meta = stateMeta(segment.state);
    const button = document.createElement("button");
    button.className = "replay-timeline-segment";
    button.type = "button";
    button.dataset.state = segment.state;
    button.style.left = `${(segment.start / duration) * 100}%`;
    button.style.width = `${Math.max(((segment.end - segment.start) / duration) * 100, 0.15)}%`;
    button.style.setProperty("--segment-color", meta.color);
    const target = clamp((segment.start + segment.end) / 2, 0, duration);
    button.title = `${meta.label} at ${formatChartTime(target)}`;
    button.setAttribute("aria-label", `Seek to ${formatChartTime(target)}, ${meta.label}`);
    button.addEventListener("click", (event) => {
      if (event.detail === 0) onSeek?.(target);
    });
    fragment.append(button);
  });
  const cursor = document.createElement("span");
  cursor.className = "replay-timeline-cursor";
  cursor.setAttribute("aria-hidden", "true");
  fragment.append(cursor);
  container.replaceChildren(fragment);
  let pointerActive = false;
  const seekFromPointer = (event) => {
    const bounds = container.getBoundingClientRect();
    if (bounds.width <= 0) return;
    const fraction = clamp((event.clientX - bounds.left) / bounds.width, 0, 1);
    onSeek?.(fraction * duration);
  };
  container.onpointerdown = (event) => {
    if (event.button !== 0) return;
    pointerActive = true;
    container.setPointerCapture?.(event.pointerId);
    seekFromPointer(event);
  };
  container.onpointermove = (event) => {
    if (pointerActive) seekFromPointer(event);
  };
  container.onpointerup = (event) => {
    if (!pointerActive) return;
    seekFromPointer(event);
    pointerActive = false;
    if (container.hasPointerCapture?.(event.pointerId)) {
      container.releasePointerCapture(event.pointerId);
    }
  };
  container.onpointercancel = () => {
    pointerActive = false;
  };
  return cursor;
}

export function aggregatePeople(people, expectedParticipants, capturedAt) {
  const measurable = people.filter((person) => STATE_META[person.feedback_3class] && person.policy_status !== "no_strong_signal");
  const count = measurable.length;
  const stateCount = (state) => measurable.filter((person) => person.feedback_3class === state).length;
  const highlyEngagedCount = stateCount("highly_engaged");
  const engagedCount = stateCount("engaged");
  const followingCount = engagedCount + highlyEngagedCount;
  const denominator = Math.max(count, 1);
  const coverageRate = Math.min(count / Math.max(expectedParticipants, 1), 1);
  const followingRate = count ? followingCount / denominator : 0;
  const highlyEngagedRate = count ? highlyEngagedCount / denominator : 0;
  const engagedRate = count ? engagedCount / denominator : 0;
  const confusionRate = count ? stateCount("confused") / denominator : 0;
  const attentionDriftRate = count ? stateCount("low_re_engage") / denominator : 0;
  const guidance = roomGuidance(count, followingRate, confusionRate, attentionDriftRate);
  return {
    captured_at: capturedAt,
    expected_participants: expectedParticipants,
    measurable_people: count,
    coverage_rate: coverageRate,
    following_count: followingCount,
    following_rate: followingRate,
    highly_engaged_count: highlyEngagedCount,
    highly_engaged_rate: highlyEngagedRate,
    engaged_count: engagedCount,
    engaged_rate: engagedRate,
    confused_count: stateCount("confused"),
    confusion_rate: confusionRate,
    attention_drift_count: stateCount("low_re_engage"),
    attention_drift_rate: attentionDriftRate,
    ...guidance,
  };
}

export function timelinePlayheadPosition(playheadTime, firstTime, lastTime) {
  const value = Number(playheadTime);
  const start = Number(firstTime);
  const end = Number(lastTime);
  if (!Number.isFinite(value) || !Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
    return null;
  }
  return clamp((value - start) / (end - start), 0, 1);
}

export function reportStateShares(sample) {
  const measurableValue = sample?.measurable_people;
  if (measurableValue != null) {
    const measurable = Number(measurableValue);
    if (!Number.isFinite(measurable) || measurable <= 0) return null;
  }
  const rate = (value) => {
    const number = Number(value);
    return Number.isFinite(number) ? Math.max(number, 0) : 0;
  };
  const hasFollowingRate = sample?.following_rate != null
    && Number.isFinite(Number(sample.following_rate));
  const engaged = hasFollowingRate
    ? rate(sample.following_rate)
    : rate(sample?.highly_engaged_rate) + rate(sample?.engaged_rate);
  const confused = rate(sample?.confusion_rate);
  const drifting = rate(sample?.attention_drift_rate);
  const total = engaged + confused + drifting;
  if (total <= 0) return null;
  const normalizedEngaged = engaged / total;
  const normalizedConfused = confused / total;
  return {
    engaged: normalizedEngaged,
    confused: normalizedConfused,
    drifting: Math.max(0, 1 - normalizedEngaged - normalizedConfused),
  };
}

export function reportChartSeekTime(localX, chartWidth, timeline) {
  const pointer = Number(localX);
  const width = Number(chartWidth);
  const plotWidth = width - REPORT_CHART_INSET.left - REPORT_CHART_INSET.right;
  if (!Number.isFinite(pointer) || !Number.isFinite(width) || plotWidth <= 0) return null;
  const prepared = prepareReportTimeline(timeline);
  if (!prepared.length) return null;
  const firstTime = prepared[0].captured_at;
  const duration = Math.max(prepared[prepared.length - 1].captured_at - firstTime, 1);
  const position = clamp((pointer - REPORT_CHART_INSET.left) / plotWidth, 0, 1);
  return firstTime + position * duration;
}

export function drawReportChart(canvas, timeline, playheadTime = null) {
  const rect = resizeCanvas(canvas);
  const context = canvas.getContext("2d");
  if (!context) return;
  delete canvas.dataset.playheadTime;
  const scale = canvas.width / rect.width;
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.clearRect(0, 0, rect.width, rect.height);
  context.fillStyle = "#101820";
  context.fillRect(0, 0, rect.width, rect.height);
  const inset = REPORT_CHART_INSET;
  const plotWidth = Math.max(rect.width - inset.left - inset.right, 1);
  const prepared = prepareReportTimeline(timeline);
  if (!prepared.length) {
    context.fillStyle = "#a3b1bb";
    context.fillText("No visible cues were measured.", inset.left, inset.top + 32);
    return;
  }
  const firstTime = prepared[0].captured_at;
  const measuredEnd = prepared[prepared.length - 1].captured_at;
  const duration = Math.max(measuredEnd - firstTime, 1);
  const lastTime = firstTime + duration;
  const xFor = (sample) => inset.left + ((sample.captured_at - firstTime) / duration) * plotWidth;
  const plotTop = inset.top;
  const plotHeight = Math.max(120, rect.height - inset.top - inset.bottom);
  const plotBottom = plotTop + plotHeight;
  drawAudienceDistributionTimeline(context, prepared, xFor, plotTop, plotHeight, firstTime, lastTime);

  context.strokeStyle = "rgba(8, 13, 18, 0.24)";
  context.lineWidth = 1;
  [0, 0.5, 1].forEach((fraction) => {
    const y = plotTop + fraction * plotHeight;
    context.beginPath();
    context.moveTo(inset.left, y);
    context.lineTo(inset.left + plotWidth, y);
    context.stroke();
  });
  context.strokeStyle = "rgba(8, 13, 18, 0.15)";
  [firstTime, firstTime + duration / 2, lastTime].forEach((time) => {
    const x = xFor({ captured_at: time });
    context.beginPath();
    context.moveTo(x, plotTop);
    context.lineTo(x, plotBottom);
    context.stroke();
  });
  context.strokeStyle = "#455664";
  context.strokeRect(inset.left, plotTop, plotWidth, plotHeight);

  context.fillStyle = "#a3b1bb";
  context.font = '12px "Inter", sans-serif';
  context.textAlign = "right";
  context.fillText("100%", inset.left - 9, plotTop + 4);
  context.fillText("50%", inset.left - 9, plotTop + plotHeight / 2 + 4);
  context.fillText("0%", inset.left - 9, plotBottom + 4);
  context.textAlign = "left";
  context.fillText("0:00", inset.left, rect.height - 8);
  context.textAlign = "center";
  context.fillText(formatChartTime(duration / 2), inset.left + plotWidth / 2, rect.height - 8);
  context.textAlign = "right";
  context.fillText(formatChartTime(duration), inset.left + plotWidth, rect.height - 8);
  context.textAlign = "left";

  const playheadPosition = timelinePlayheadPosition(playheadTime, firstTime, lastTime);
  if (playheadPosition != null) {
    const x = inset.left + playheadPosition * plotWidth;
    context.save();
    context.strokeStyle = "#edf3f5";
    context.shadowColor = "rgba(16, 31, 27, 0.5)";
    context.shadowBlur = 5;
    context.lineWidth = 3;
    context.beginPath();
    context.moveTo(x, plotTop - 6);
    context.lineTo(x, plotBottom + 6);
    context.stroke();
    context.shadowBlur = 0;
    context.fillStyle = "#f18d83";
    context.beginPath();
    context.moveTo(x - 7, plotTop - 8);
    context.lineTo(x + 7, plotTop - 8);
    context.lineTo(x, plotTop + 1);
    context.closePath();
    context.fill();
    context.restore();
    canvas.dataset.playheadTime = String(Number(playheadTime));
  }
}

export function prepareReportTimeline(timeline) {
  const prepared = (Array.isArray(timeline) ? timeline : [])
    .filter((sample) => Number.isFinite(Number(sample?.captured_at)))
    .map((sample) => {
      const measurable = Number(sample?.measurable_people || 0);
      const currentVisible = Number(sample?.current_visible_people ?? measurable);
      const recentCues = Number(sample?.recent_cue_people || 0);
      return {
        ...sample,
        captured_at: Number(sample.captured_at),
        current_visible_people: currentVisible,
        recent_cue_people: recentCues,
        chart_shares: reportStateShares(sample),
        chart_state: measurable > 0 ? dominantRoomState(sample) : null,
      };
    })
    .sort((first, second) => first.captured_at - second.captured_at);
  return prepared.map((sample, index) => {
    if (!sample.chart_state) return sample;
    const nearby = prepared
      .slice(Math.max(0, index - 1), index + 2)
      .filter((candidate) => candidate.chart_state && Math.abs(candidate.captured_at - sample.captured_at) <= 5);
    const counts = nearby.reduce((result, candidate) => ({
      ...result,
      [candidate.chart_state]: Number(result[candidate.chart_state] || 0) + 1,
    }), {});
    const [mode, modeCount] = Object.entries(counts).sort((first, second) => Number(second[1]) - Number(first[1]))[0] || [];
    return { ...sample, chart_state: Number(modeCount || 0) >= 2 ? mode : sample.chart_state };
  });
}

function dominantRoomState(sample) {
  const confusion = Number(sample?.confusion_rate || 0);
  const drift = Number(sample?.attention_drift_rate || 0);
  const highlyEngaged = Number(sample?.highly_engaged_rate || 0);
  const engaged = Number(sample?.engaged_rate ?? sample?.following_rate ?? 0);
  if (confusion >= 0.25 && confusion >= drift) return "confused";
  if (drift >= 0.25) return "low_re_engage";
  if (highlyEngaged >= 0.5 && highlyEngaged >= engaged) return "highly_engaged";
  return "engaged";
}

function drawAudienceDistributionTimeline(context, samples, xFor, top, height, firstTime, lastTime) {
  const spans = timelineSpans(samples, xFor, firstTime, lastTime);
  context.fillStyle = "#19232d";
  context.fillRect(xFor({ captured_at: firstTime }), top, xFor({ captured_at: lastTime }) - xFor({ captured_at: firstTime }), height);
  spans.forEach((span) => {
    const shares = span.sample.chart_shares;
    if (!shares) return;
    const width = Math.max(span.width + 0.5, 1);
    const driftingHeight = height * shares.drifting;
    const confusedHeight = height * shares.confused;
    const engagedHeight = Math.max(height - driftingHeight - confusedHeight, 0);
    context.fillStyle = stateMeta("low_re_engage").color;
    context.fillRect(span.x, top, width, driftingHeight);
    context.fillStyle = stateMeta("confused").color;
    context.fillRect(span.x, top + driftingHeight, width, confusedHeight);
    context.fillStyle = stateMeta("engaged").color;
    context.fillRect(span.x, top + driftingHeight + confusedHeight, width, engagedHeight);
  });
}

function timelineSpans(samples, xFor, firstTime, lastTime) {
  return samples.map((sample, index) => {
    const previous = samples[index - 1];
    const next = samples[index + 1];
    const start = previous ? (previous.captured_at + sample.captured_at) / 2 : firstTime;
    const end = next ? (sample.captured_at + next.captured_at) / 2 : lastTime;
    const x = xFor({ captured_at: start });
    return { sample, x, width: Math.max(xFor({ captured_at: end }) - x, 1) };
  });
}

function formatChartTime(seconds) {
  const safe = Math.max(0, Math.round(Number(seconds) || 0));
  return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, "0")}`;
}

// Use the bundled sample artwork only in the guided demo, never on captured tiles.
let demoPortraits;
function drawDemoTiles(context, width, height, people, expectedParticipants) {
  const grid = gridDimensions(expectedParticipants, width / Math.max(height, 1));
  demoPortraits ??= Array.from({ length: 6 }, (_, index) => {
    const portrait = new Image();
    portrait.src = `/static/assets/participant-${String(index + 1).padStart(2, "0")}.svg`;
    return portrait;
  });
  const gap = width > 700 ? 10 : 5;
  const tileWidth = (width - gap * (grid.columns + 1)) / grid.columns;
  const tileHeight = (height - gap * (grid.rows + 1)) / grid.rows;
  people.forEach((person, index) => {
    const tileIndex = Number.isInteger(person.tile_index) ? person.tile_index : index;
    const column = tileIndex % grid.columns;
    const row = Math.floor(tileIndex / grid.columns);
    const x = gap + column * (tileWidth + gap);
    const y = gap + row * (tileHeight + gap);
    const meta = stateMeta(person.feedback_3class);
    context.save();
    context.beginPath();
    context.roundRect(x, y, tileWidth, tileHeight, 7);
    context.clip();
    context.fillStyle = ["#1b2b41", "#182539", "#1b3043"][index % 3];
    context.fillRect(x, y, tileWidth, tileHeight);
    const portrait = demoPortraits[index % demoPortraits.length];
    const portraitWidth = Math.min(tileWidth * .85, Math.max(0, tileHeight - 32), 220);
    if (portrait.complete && portrait.naturalWidth && portraitWidth > 0) {
      context.drawImage(portrait, x + (tileWidth - portraitWidth) / 2,
        y + (tileHeight - 28 - portraitWidth * .9) / 2, portraitWidth, portraitWidth * .9);
    }
    const labelHeight = Math.min(27, Math.max(21, tileHeight * .16));
    context.fillStyle = meta.color;
    context.fillRect(x, y + tileHeight - labelHeight - 4, tileWidth, labelHeight + 4);
    drawCueLabel(context, { x, y, width: tileWidth, height: tileHeight }, meta.short, person.confidence);
    context.restore();
  });
}

function drawDetectedTiles(context, target, people) {
  const captions = [];
  people.forEach((person) => {
    const box = faceDisplayBox(person, target);
    if (!box) return;
    const meta = stateMeta(person.feedback_3class);
    const recent = person.visible_now === false;
    context.save();
    context.globalAlpha = recent ? 0.72 : 1;
    context.strokeStyle = meta.color;
    context.lineWidth = 3;
    context.setLineDash(recent ? [8, 6] : []);
    context.strokeRect(box.x + 1.5, box.y + 1.5, Math.max(box.width - 3, 1), Math.max(box.height - 3, 1));
    context.setLineDash([]);
    drawCueLabel(context, box, recent ? `${meta.short} · recent` : meta.short, person.confidence, target, captions);
    context.restore();
  });
}

function drawCueLabel(context, box, state, confidence, target, captions) {
  const { x, y, width, height } = box;
  const compact = width < 110;
  const padding = compact ? 5 : 7;
  const labelHeight = compact ? 18 : Math.min(27, Math.max(21, height * 0.16));
  const score = Math.round(clamp(Number(confidence || 0), 0, 1) * 100);
  context.save();
  context.font = `500 ${compact ? 11 : 13}px "Inter", "Segoe UI", sans-serif`;
  const full = `${state} · ${score}%`;
  const label = context.measureText(full).width + 2 * padding <= width - 4 ? full : state;
  const required = Math.ceil(context.measureText(label).width) + 2 * padding;
  const w = Math.max(width - 4, required);
  let left = x + 2;
  let top = y + height - labelHeight - 2;

  // Keep small faces visible. In dense galleries the outline and sidebar
  // still convey the state when two captions would collide.
  if (target) {
    left = clamp(x + (width - w) / 2, target.x, target.x + target.width - w);
    if (compact && y + height + labelHeight <= target.y + target.height) top = y + height;
    const overlaps = captions.some(c =>
      left < c.right && left + w > c.left && top < c.bottom && top + labelHeight > c.top);
    if (overlaps || required > target.width || height < labelHeight) {
      context.restore();
      return;
    }
    captions.push({ left, top, right: left + w, bottom: top + labelHeight });
  }
  context.fillStyle = "rgba(8,13,18,0.94)";
  context.fillRect(left, top, w, labelHeight);
  context.textBaseline = "middle";
  context.fillStyle = "#edf3f5";
  context.fillText(label, left + padding, top + labelHeight / 2, w - 2 * padding);
  context.restore();
}

export function faceDisplayBox(person, target) {
  const values = [person.bbox_left, person.bbox_top, person.bbox_right, person.bbox_bottom].map(Number);
  if (!values.every(Number.isFinite)) return null;
  const [left, top, right, bottom] = values;
  if (right <= left || bottom <= top) return null;
  const centerX = clamp((left + right) / 2, 0, 1);
  const centerY = clamp((top + bottom) / 2, 0, 1);
  const width = clamp((right - left) * 1.08, 0.035, 0.40);
  const height = clamp((bottom - top) * 1.08, 0.05, 0.58);
  const displayLeft = clamp(centerX - width / 2, 0, 1 - width);
  const displayTop = clamp(centerY - height / 2, 0, 1 - height);
  return {
    x: target.x + displayLeft * target.width,
    y: target.y + displayTop * target.height,
    width: width * target.width,
    height: height * target.height,
  };
}

function roomGuidance(measurablePeople, following, confusion, drift) {
  if (measurablePeople <= 0) return { action: "observe", title: "Waiting for a visible cue", message: "Keep the Zoom gallery visible while ATTENTRIX looks again.", signal_status: "waiting" };
  if (confusion >= 0.25 && confusion >= drift) return measurablePeople === 1
    ? { action: "clarify", title: "A visible cue suggests confusion", message: "Check understanding before changing the pace.", signal_status: "ready" }
    : { action: "clarify", title: "Check understanding", message: "Pause briefly and clarify the current point.", signal_status: "ready" };
  if (drift >= 0.25) return measurablePeople === 1
    ? { action: "re_engage", title: "A visible cue suggests drift", message: "Invite a response, then check the room again.", signal_status: "ready" }
    : { action: "re_engage", title: "Bring the room back", message: "Invite a response or change the pace.", signal_status: "ready" };
  if (following >= 0.75) return measurablePeople === 1
    ? { action: "continue", title: "The visible cue is following", message: "Continue, then check the wider room again.", signal_status: "ready" }
    : { action: "continue", title: "The room is with you", message: "Continue at the current pace.", signal_status: "ready" };
  return { action: "monitor", title: "Keep an eye on the room", message: "Continue, then check the room again shortly.", signal_status: "ready" };
}

function gridDimensions(count, aspect) {
  const safeCount = Math.max(1, Math.min(Number(count) || 1, 49));
  const columns = Math.min(Math.ceil(Math.sqrt(safeCount)), 7);
  const rows = Math.ceil(safeCount / columns);
  return { columns, rows };
}

function containRect(width, height, aspect) {
  const containerAspect = width / Math.max(height, 1);
  if (aspect > containerAspect) {
    const targetHeight = width / aspect;
    return { x: 0, y: (height - targetHeight) / 2, width, height: targetHeight };
  }
  const targetWidth = height * aspect;
  return { x: (width - targetWidth) / 2, y: 0, width: targetWidth, height };
}

function resizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(rect.width, 1);
  const height = Math.max(rect.height, 1);
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  const nextWidth = Math.round(width * pixelRatio);
  const nextHeight = Math.round(height * pixelRatio);
  if (canvas.width !== nextWidth || canvas.height !== nextHeight) {
    canvas.width = nextWidth;
    canvas.height = nextHeight;
  }
  return { width, height };
}

function clamp(value, minimum, maximum) {
  return Math.min(Math.max(value, minimum), maximum);
}
