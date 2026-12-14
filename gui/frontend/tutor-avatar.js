// "Nour" — an original illustrated tutor character drawn as inline SVG.
// Moods: wave (home), waiting, explain, happy, concerned, guard (Progress Monitor override).

const TUTOR_NAME = "Nour";

function tutorAvatarSVG(mood = "explain", idSuffix = "") {
  const id = (name) => `${name}${idSuffix}`;

  const brows = {
    wave: `<path d="M74 78 Q83 72 92 77" /><path d="M108 77 Q117 72 126 78" />`,
    waiting: `<path d="M74 77 Q83 73 92 77" /><path d="M108 77 Q117 73 126 77" />`,
    explain: `<path d="M74 77 Q83 72 92 76" /><path d="M108 74 Q117 69 126 74" />`,
    happy: `<path d="M74 75 Q83 68 92 74" /><path d="M108 74 Q117 68 126 75" />`,
    concerned: `<path d="M74 74 Q83 76 92 80" /><path d="M108 80 Q117 76 126 74" />`,
    guard: `<path d="M74 74 L92 79" /><path d="M108 79 L126 74" />`,
  }[mood];

  const eyes = mood === "happy"
    ? `<path class="tutor-eye-happy" d="M77 93 Q83 87 89 93" /><path class="tutor-eye-happy" d="M111 93 Q117 87 123 93" />`
    : `<g class="tutor-eyes"><circle cx="83" cy="92" r="4.2" /><circle cx="117" cy="92" r="4.2" />
         <circle cx="84.6" cy="90.4" r="1.3" fill="#fff" /><circle cx="118.6" cy="90.4" r="1.3" fill="#fff" /></g>`;

  const mouth = {
    wave: `<path d="M88 112 Q100 123 112 112" class="tutor-mouth" />`,
    waiting: `<path d="M90 113 Q100 119 110 113" class="tutor-mouth" />`,
    explain: `<path d="M88 112 Q100 121 112 112" class="tutor-mouth" />`,
    happy: `<path d="M86 110 Q100 128 114 110 Z" fill="#7a2e2e" /><path d="M92 118 Q100 123 108 118" fill="#e86f6f" />`,
    concerned: `<path d="M90 117 Q95 113 100 116 Q105 119 110 115" class="tutor-mouth" />`,
    guard: `<path d="M91 115 L109 115" class="tutor-mouth" />`,
  }[mood];

  // Right arm (viewer's right) changes with the mood; left arm rests.
  const arm = {
    wave: `<g class="tutor-wave-arm"><path d="M146 170 Q168 140 170 112" class="tutor-sleeve" /><circle cx="170" cy="106" r="10" class="tutor-skin" />
           <path d="M163 99 L161 92 M169 97 L169 89 M175 98 L177 91" class="tutor-finger" /></g>`,
    waiting: `<path d="M146 172 Q160 190 140 200" class="tutor-sleeve" /><rect x="112" y="186" width="40" height="28" rx="4" class="tutor-book" /><path d="M132 188 L132 212" stroke="#fff" stroke-width="2" opacity=".6" />`,
    explain: `<path d="M146 170 Q170 160 186 140" class="tutor-sleeve" /><circle cx="189" cy="136" r="9" class="tutor-skin" /><path d="M195 131 L203 125" class="tutor-finger" />`,
    happy: `<path d="M146 170 Q170 150 172 128" class="tutor-sleeve" /><rect x="162" y="110" width="20" height="18" rx="7" class="tutor-skin" /><path d="M166 116 H178 M166 121 H178" stroke="#d9a07f" stroke-width="2" stroke-linecap="round" />`,
    concerned: `<path d="M146 172 Q150 140 128 128" class="tutor-sleeve" /><circle cx="124" cy="126" r="9" class="tutor-skin" />`,
    guard: `<path d="M146 172 Q150 186 132 190" class="tutor-sleeve" />`,
  }[mood];

  const extras = {
    wave: `<g class="tutor-spark"><path d="M30 60 l4 10 l10 4 l-10 4 l-4 10 l-4 -10 l-10 -4 l10 -4z" /></g>`,
    waiting: `<g class="tutor-dots"><circle cx="152" cy="66" r="4" /><circle cx="164" cy="60" r="4" /><circle cx="176" cy="54" r="4" /></g>`,
    explain: ``,
    happy: `<g class="tutor-spark"><path d="M26 64 l4 10 l10 4 l-10 4 l-4 10 l-4 -10 l-10 -4 l10 -4z" /><path d="M176 44 l3 7 l7 3 l-7 3 l-3 7 l-3 -7 l-7 -3 l7 -3z" /><path d="M40 30 l2 5 l5 2 l-5 2 l-2 5 l-2 -5 l-5 -2 l5 -2z" /></g>`,
    concerned: `<path d="M140 62 Q146 72 140 78 Q134 72 140 62 Z" class="tutor-sweat" />`,
    guard: `<g class="tutor-shield"><path d="M100 150 L132 160 Q132 196 100 212 Q68 196 68 160 Z" /><path d="M100 168 L100 188" stroke="#fff" stroke-width="6" stroke-linecap="round" /><circle cx="100" cy="199" r="3.6" fill="#fff" /></g>`,
  }[mood];

  return `
  <svg class="tutor-svg mood-${mood}" viewBox="0 0 210 230" role="img" aria-label="${TUTOR_NAME}, the AI tutor (${mood})">
    <defs>
      <linearGradient id="${id("tbg")}" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="var(--accent)" stop-opacity=".28" />
        <stop offset="1" stop-color="var(--secondary)" stop-opacity=".12" />
      </linearGradient>
      <clipPath id="${id("tclip")}"><circle cx="105" cy="118" r="104" /></clipPath>
    </defs>
    <circle cx="105" cy="118" r="104" fill="url(#${id("tbg")})" class="tutor-halo" />
    <g clip-path="url(#${id("tclip")})">
      <g class="tutor-body">
        <!-- back hair -->
        <path d="M54 92 Q50 150 64 158 L136 158 Q150 150 146 92 Z" class="tutor-hair" />
        <!-- torso -->
        <path d="M44 232 Q46 170 100 160 Q154 170 156 232 Z" class="tutor-sweater" />
        <path d="M86 160 L100 184 L114 160 Z" fill="#fff" />
        <rect x="118" y="190" width="22" height="13" rx="3" class="tutor-badge" />
        <text x="129" y="200" text-anchor="middle" class="tutor-badge-text">AI</text>
        <!-- neck -->
        <rect x="90" y="132" width="20" height="30" rx="8" class="tutor-skin" />
        <!-- left arm (resting) -->
        <path d="M56 172 Q46 196 58 214" class="tutor-sleeve" />
        ${arm}
        <!-- head -->
        <ellipse cx="57" cy="96" rx="7" ry="10" class="tutor-skin" />
        <ellipse cx="143" cy="96" rx="7" ry="10" class="tutor-skin" />
        <ellipse cx="100" cy="94" rx="44" ry="47" class="tutor-skin" />
        <circle cx="73" cy="108" r="7" class="tutor-blush" />
        <circle cx="127" cy="108" r="7" class="tutor-blush" />
        <!-- front hair: bob with side-swept fringe -->
        <path d="M54 96 Q52 44 100 42 Q150 42 147 96 Q140 70 118 62 Q98 74 70 70 Q60 80 54 96 Z" class="tutor-hair" />
        <circle cx="134" cy="50" r="13" class="tutor-hair" />
        <!-- brows, eyes, glasses, mouth -->
        <g class="tutor-brows">${brows}</g>
        ${eyes}
        <g class="tutor-glasses">
          <rect x="70" y="80" width="27" height="24" rx="9" />
          <rect x="103" y="80" width="27" height="24" rx="9" />
          <path d="M97 90 Q100 87 103 90" />
        </g>
        ${mouth}
        ${extras}
      </g>
    </g>
  </svg>`;
}

function tutorMoodForStep(step) {
  if (!step) return "waiting";
  if (step.forced_revision) return "guard";
  if (step.correct === true) return "happy";
  if (step.correct === false) return "concerned";
  return "explain";
}

function tutorActionLabel(actionId, metadata) {
  const activities = ["Lesson", "Easy practice", "Hard practice", "Revision"];
  const topic = metadata && metadata.nodes ? metadata.nodes[Math.floor(actionId / 4)] : null;
  const topicName = topic ? topic.name : `topic ${Math.floor(actionId / 4)}`;
  return { activity: activities[actionId % 4], topic: topicName };
}

function tutorSpeech(step, metadata) {
  if (!step) {
    return {
      tag: "Ready",
      html: `Pick a student on the left and press <strong>Run Episode</strong> — I'll start teaching and tell you why I choose every activity.`,
    };
  }
  const act = `<strong>${step.activity_name}</strong> on <strong>${step.topic_name}</strong>`;
  if (step.forced_revision) {
    const rec = tutorActionLabel(step.recommended_action, metadata);
    const same = step.recommended_action === step.executed_action;
    const changed = same
      ? `My Progress Monitor agreed with my plan and locked it in:`
      : `I wanted <em>${rec.activity} on ${rec.topic}</em>, but my Progress Monitor stepped in — the student had stopped improving.`;
    return {
      tag: "Monitor override",
      html: `${changed} We're switching to ${act}, the weakest topic that's open right now.`,
    };
  }
  if (step.correct === true) {
    return { tag: "Great answer", html: `${act} — and the answer was correct! 🎉 I'll keep building on this.` };
  }
  if (step.correct === false) {
    return { tag: "Tricky one", html: `${act}. That answer was wrong — no worries, I'm watching this topic and will adjust the next step.` };
  }
  return { tag: "Explaining", html: `Next up: ${act}.` };
}
