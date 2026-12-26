package com.sightsync.app

import java.util.Locale

/**
 * Scans text ML Kit has already recognised for a small set of words that matter for safe,
 * independent indoor navigation -- washrooms, exits, stairs, hazard notices -- and speaks a
 * short announcement the moment one is spotted, automatically, without the user having to ask.
 * Distinct from the manual "Read text aloud" button (which reads everything present, once, on
 * request); this runs continuously in the background and is deliberately narrow: only words
 * where missing the sign has a real safety or dignity cost get announced at all, so the user
 * isn't drowned in random incidental text (posters, product labels, etc.) the camera happens
 * to pass.
 *
 * Whole-word matching (not a plain substring search) matters here: a naive `contains("men")`
 * would also fire on "women", "moment", "equipment" and so on. Each keyword is matched with a
 * word-boundary regex instead, so "men" only matches the standalone word "men", not a substring
 * of something else.
 */
class SignageReader(
    private val speech: SpeechManager,
    private val cooldownMs: Long = 20_000L
) {
    private val lastAnnouncedAtMs = HashMap<String, Long>()

    /** Call with whatever text was just recognised in a camera frame. Announces at most one
     *  match per call (the highest-priority one found), and only once per [cooldownMs] window
     *  per keyword, so standing near the same sign doesn't repeat it every couple of seconds. */
    fun checkText(recognizedText: String) {
        if (recognizedText.isBlank()) return
        val lower = recognizedText.lowercase(Locale.US)

        for ((keyword, pattern, phrase) in KEYWORDS) {
            if (pattern.containsMatchIn(lower)) {
                val now = System.currentTimeMillis()
                val last = lastAnnouncedAtMs[keyword] ?: 0L
                if (now - last >= cooldownMs) {
                    lastAnnouncedAtMs[keyword] = now
                    speech.speakText(phrase, urgent = true)
                }
                return
            }
        }
    }

    private data class Keyword(val id: String, val pattern: Regex, val phrase: String)

    companion object {
        // Checked in order, first match per call wins -- hazard/safety words are listed first
        // so they take priority over, say, a washroom sign spotted in the same frame.
        private val KEYWORDS: List<Keyword> = listOf(
            "fire" to "Sign ahead: fire safety notice",
            "danger" to "Sign ahead: danger",
            "caution" to "Sign ahead: caution",
            "emergency" to "Sign ahead: emergency",
            "exit" to "Sign ahead: exit",
            "entrance" to "Sign ahead: entrance",
            "stairs" to "Sign ahead: stairs",
            "staircase" to "Sign ahead: stairs",
            "elevator" to "Sign ahead: elevator",
            "lift" to "Sign ahead: lift",
            "washroom" to "Sign ahead: washroom",
            "restroom" to "Sign ahead: restroom",
            "toilet" to "Sign ahead: toilet",
            "women" to "Sign ahead: women's washroom",
            "ladies" to "Sign ahead: women's washroom",
            "men" to "Sign ahead: men's washroom",
            "gents" to "Sign ahead: men's washroom"
        ).map { (word, phrase) -> Keyword(word, Regex("\\b${Regex.escape(word)}\\b"), phrase) }
    }
}
