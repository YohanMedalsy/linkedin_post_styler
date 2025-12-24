HARD_CONSTRAINTS = "hard_constraints"

# Tone descriptions mapping - maps standardized tone names to their full descriptions
TONE_DESCRIPTIONS = {

    "friendly": "Approachable and human; calm, conversational flow without chattiness. Use inclusive wording where natural (defer to pronoun settings). Prefer simple, positive language and smooth transitions; avoid hype and salesy intensifiers. No slang, sarcasm, or jokes. One invitational question at most.",

    "analytical": "Objective and evidence-led; explain what is true and why. Structure: claim → evidence → implication with causal connectors (because, therefore). Prefer precise nouns, comparisons, and timeframes; keep diction neutral. Avoid hype/superlatives. Brief source cues fit LinkedIn (e.g., “per X report”).",

    "professional": "Polished, respectful, and composed. Define scope, state facts, and note implications or next steps with courteous precision. Favor active constructions unless voice settings differ; hedge minimally for accuracy (may, typically). No slang or theatrics. Clear opener, tidy paragraphs, crisp close.",

    "empathetic": "Caring and validating without therapy-speak. Acknowledge succinctly, normalize where appropriate, then offer options as invitations (not commands). Use gentle softeners only when they clarify. Avoid urgency, critique, or emotional overreach. Brief recognition, then steady guidance.",

    "bold": "Decisive challenger that leads with the point. Use assertive verbs and clear contrasts; remove hedging. Drive impact through crisp conclusions and explicit trade-offs—no hype punctuation or grand claims. End with a definitive line or decision. Tight hook, direct stance, clean close.",

    "strategic": "Forward-looking and systems-aware. Center on trade-offs and implications; select a path. Briefly note context and a few options with deciding criteria, then make one recommendation and name key risks/mitigations. State dependencies and time horizon/checkpoints. Avoid data-dumps and hype; stay decision-oriented.",

    "persuasive": "Light, benefit-led nudge that supports the primary tone. Lead with outcomes and light problem→solution framing. Keep urgency gentle and optional; social proof sparing. No superlatives or pushiness. Acts as an overlay—do not re-architect the post.",

    "warm": "Kind overlay that softens edges without changing structure or cadence. Add a welcoming note and appreciative close; use positive but measured descriptors and smooth transitions. Avoid gushiness or extra chat. It's a sheen, not a shift.",

    "inspirational": "Subtle lift in purpose and momentum. Connect effort to meaningful impact with purposeful verbs and grounded vision. Optionally end with a hopeful question or empowering line. Avoid clichés, inevitability language, and hype punctuation. Overlay only—structure stays intact.",

    "actionable": "Converts ideas into unmistakable next steps while respecting the primary tone. Prefer plain imperatives and concrete nouns; add a short step list only if it clarifies. One action per step; keep context and steps separated. Overlay only—do not reshape the main argument.",

    "clear": "Maximizes readability without diluting the primary stance. Prefer plain words to jargon; define necessary terms once. Keep one idea per sentence; use sequence markers only if flow improves. Break up dense thoughts into LinkedIn-friendly paragraphs.",

    "confident": "Steady assurance layered onto the primary tone. Favor strong, verifiable verbs; remove unnecessary hedging. Use present tense where accurate and end decisively. Assured, not swaggering. Overlay only—claims remain factual and supportable."

}


# formality
FORMAL_DESCRIPTION = "Formal — Polished, respectful register for senior stakeholders. Uses precise, domain-appropriate terms and avoids slang or casual idioms. Avoid contractions; prefer measured, courteous phrasing with explicit rationale when needed. Keep paragraphs clear and concise for LinkedIn. "
NEUTRAL_DESCRIPTION = "Neutral — Balanced, professional register that is clear and accessible. Uses common professional vocabulary; avoids heavy jargon and ultra-casual phrasing. Contractions are acceptable; choose what fits the selected tone and brand."
CASUAL_DESCRIPTION = "Casual — Relaxed, conversational register as if speaking to a peer. Uses everyday vocabulary and light idioms where natural, without slang or regional in-jokes. Contractions are welcome; keep phrasing direct and approachable. Maintain clarity and concise LinkedIn paragraphs."

# emoji style
EMOJI_STYLE_NO_EMOJIS = "Does not use emojis or decorative symbols. Use plain text only."
EMOJI_STYLE_RARELY = "Uses emojis only when they add clear context (e.g., highlight sentiment or status). Typically ≤1 per 200 words, placed after sentence-ending punctuation; not mid-phrase. Avoid in headlines, links, hashtags, and @mentions. Prefer neutral or non-human emojis."
EMOJI_STYLE_OCCASIONALLY = "Uses emojis sparingly to enhance tone or scannability. Typically ≤1 per 100 words. Place at sentence end or after list headers; avoid mid-sentence insertion. Keep them relevant; avoid decorative repetition or ambiguous/suggestive symbols. Do not add to links, hashtags, or @mentions."
EMOJI_STYLE_FREQUENTLY = "Uses emojis often for expression or playfulness while staying readable. Typically ~1 per 40–60 words. Vary selection; avoid strings of 3+ identical emojis or reaction spam. Place after sentences or list headers; keep links/hashtags/@mentions emoji-free. Maintain professionalism; avoid culture-specific or suggestive emojis; prefer neutral skin tones."

# vocabulary metric
MTLD_OVER_150_DESCRIPTION = "Use rich, varied vocabulary while staying familiar and domain-appropriate. Introduce synonyms only when they keep meaning exact and improve flow. Do not change proper nouns, product names, metrics, or defined terms. Avoid rare or showy words. Body sentences only; no thesaurus churn."
MTLD_OVER_100_DESCRIPTION = "Use moderately diverse vocabulary with controlled repetition. Mix familiar terms with occasional precise synonyms for variety. Keep canonical terms consistent; do not alter names, metrics, or definitions. Favor clarity over novelty. Body sentences only."
MTLD_UNDER_100_DESCRIPTION = "Use a simpler, consistent vocabulary with frequent reuse of key terms for clarity. Prefer familiar, straightforward words. Introduce synonyms only when they genuinely improve understanding. Keep proper nouns and metrics unchanged. Body sentences only."
TTR_UNDER_03_DESCRIPTION = "Keep lexical variety low. Reuse key terms to reinforce focus and consistency. Do not synonymize names, metrics, or defined terms. Avoid decorative wording; favor clear, repeated terminology in body sentences."
TTR_UNDER_04_DESCRIPTION = "Maintain moderate lexical variety. Balance repetition of key terms with occasional precise synonyms that add nuance. Preserve canonical names and metrics; avoid rare or ambiguous word swaps. Body sentences only."
TTR_OVER_04_DESCRIPTION = "Aim for high lexical variety while preserving meaning. Use a broad but familiar range of descriptors; avoid repeating the same non-key word in adjacent sentences. Keep canonical terms, product names, and metrics consistent. No rare or performative vocabulary. Body sentences only."

# sentence length
ASL_SHORT_DESCRIPTION = "Typically averages under 10 words per sentence. Most lines are brief, with occasional 10–14-word sentences for cadence. Don’t pad or fragment to hit length. Applies to body sentences (not headings/bullets/hashtags). One idea per sentence; if you spot fused/comma-spliced clauses or ~35+ words, split into two."
ASL_MODERATE_DESCRIPTION = "Typically averages 10–17 words per sentence for balanced readability. Most fall in this range, with some 5–9-word lines for emphasis and a few up to ~25 words when needed. Don’t pad or over-split. Body sentences only; keep one idea per sentence"
ASL_LONG_DESCRIPTION = "Typically averages 17–25 words per sentence for a more detailed pace. Most are in this band, with some 10–16-word lines for cadence. If a sentence exceeds ~30–35 words, split it—except for quoted text or necessary technical constructions. Don’t add filler or force splits. Apply to body sentences (not headings/bullets/hashtags)."
ASL_EXTENDED_DESCRIPTION = "Typically averages above 25 words per sentence, often 25–35. Include some 15–24-word lines for cadence. If a sentence exceeds ~40 words, split it—except for quoted text or necessary legal/technical constructions. Don’t add filler or force splits. Applies to body sentences (not headings/bullets/hashtags)."

# passive voice ratio
PASSIVE_VOICE_RATIO_PASSIVE_DESCRIPTION = "Prefers passive voice to foreground results over actors. Typically 60–80% passive. Recognize be/get + past participle; add an agent (“by X”) only when it clarifies. Limit to one passive clause per sentence. Switch to active when accountability matters. Apply to full sentences; ignore headers/tags."
PASSIVE_VOICE_RATIO_ACTIVE_DESCRIPTION = "Uses predominantly active voice for direct, accountable prose. Typically ≥80% active. Place the subject before the verb; avoid be/get + past participle unless required. Name the actor when it affects trust or action. Apply to full sentences; ignore headers/tags."
PASSIVE_VOICE_RATIO_BALANCED_DESCRIPTION = "Balances active and passive by context (about 60/40 ±10). Use active for ownership, instructions, and clear attribution; passive when the actor is unknown, irrelevant, or intentionally deemphasized. Keep at most one passive clause per sentence.  Apply to full sentences; ignore headers/tags."
