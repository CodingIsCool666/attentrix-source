const BASE_STATES = [
  "engaged",
  "highly_engaged",
  "engaged",
  "engaged",
  "confused",
  "engaged",
  "highly_engaged",
  "engaged",
  "low_re_engage",
  "engaged",
  "confused",
  "engaged",
];

export function demoPeople(tick = 0) {
  return BASE_STATES.map((baseState, index) => {
    let state = baseState;
    if (tick > 5 && tick < 10 && index === 3) state = "confused";
    if (tick > 9 && index === 8) state = "engaged";
    if (tick > 12 && index === 10) state = "low_re_engage";
    const confidence = 0.72 + ((index * 7 + tick * 3) % 22) / 100;
    return {
      participant_key: `demo:${index + 1}`,
      audience_member_id: `person_${index + 1}`,
      feedback_3class: state,
      confidence: Math.min(confidence, 0.94),
      policy_status: "show_feedback",
      tile_index: index,
      visible_now: true,
    };
  });
}

export function summarizeDemoSamples(samples, expectedParticipants) {
  if (!samples.length) return emptySummary(expectedParticipants);
  const values = (key) => samples.map((sample) => Number(sample[key] || 0));
  const average = (key) => values(key).reduce((total, value) => total + value, 0) / samples.length;
  const captured = values("captured_at");
  return {
    sample_count: samples.length,
    valid_sample_count: samples.length,
    observation_rate: 1,
    duration_seconds: Math.max(...captured) - Math.min(...captured),
    expected_participants: expectedParticipants,
    average_measurable_people: average("measurable_people"),
    average_coverage_rate: average("coverage_rate"),
    average_following_rate: average("following_rate"),
    average_highly_engaged_rate: average("highly_engaged_rate"),
    average_engaged_rate: average("engaged_rate"),
    average_confusion_rate: average("confusion_rate"),
    average_attention_drift_rate: average("attention_drift_rate"),
    peak_confusion_rate: Math.max(...values("confusion_rate")),
    peak_attention_drift_rate: Math.max(...values("attention_drift_rate")),
    dominant_action: dominantValue(samples.map((sample) => sample.action)),
  };
}

function dominantValue(values) {
  const counts = new Map();
  values.forEach((value) => counts.set(value, (counts.get(value) || 0) + 1));
  return [...counts.entries()].sort((first, second) => second[1] - first[1])[0]?.[0] || "observe";
}

function emptySummary(expectedParticipants) {
  return {
    sample_count: 0,
    valid_sample_count: 0,
    observation_rate: 0,
    duration_seconds: 0,
    expected_participants: expectedParticipants,
    average_measurable_people: 0,
    average_coverage_rate: 0,
    average_following_rate: 0,
    average_highly_engaged_rate: 0,
    average_engaged_rate: 0,
    average_confusion_rate: 0,
    average_attention_drift_rate: 0,
    peak_confusion_rate: 0,
    peak_attention_drift_rate: 0,
    dominant_action: "observe",
  };
}
