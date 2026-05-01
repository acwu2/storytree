"""Predefined narrative trope events with probabilistic triggering.

This module
provides a curated catalog of narrative tropes that can be injected
during simulation to create organic variation across branches.

Each trope has a base probability, phase affinity (when in the story
it's most likely), and a description template the LLM contextualises
to the current story state.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NarrativeTrope:
    """A predefined narrative event template."""

    trope_id: str
    category: str  # weather, discovery, arrival, disruption, social, pressure, atmosphere
    name: str
    description_template: str  # LLM prompt fragment to contextualise the trope
    base_probability: float  # per-turn probability (0.0–1.0)
    phase_weights: Dict[str, float] = field(default_factory=dict)
    #   Keys: "early" (0–25%), "mid" (25–60%), "late" (60–85%), "climax" (85–100%)
    #   Values: multiplier on base_probability.  Missing key → 1.0
    visibility: str = "global"  # global | local
    cooldown: int = 2  # minimum turns after ANY event before this can fire
    max_per_sim: int = 1  # max times this trope can fire in one simulation
    incompatible_with: Tuple[str, ...] = ()  # trope_ids that block this one


# ---------------------------------------------------------------------------
# Curated trope catalog
# ---------------------------------------------------------------------------

TROPE_CATALOG: List[NarrativeTrope] = [
    # ── Weather / Environmental ──────────────────────────────────────────
    NarrativeTrope(
        trope_id="sudden_storm",
        category="weather",
        name="Sudden Storm",
        description_template=(
            "A violent storm breaks out without warning — thunder, "
            "driving rain (or snow/sand, depending on setting). Characters "
            "must seek shelter or endure the elements. Travel becomes "
            "difficult or dangerous."
        ),
        base_probability=0.04,
        phase_weights={"early": 0.4, "mid": 1.2, "late": 1.5, "climax": 0.6},
        cooldown=3,
        incompatible_with=("thick_fog", "heat_wave"),
    ),
    NarrativeTrope(
        trope_id="thick_fog",
        category="weather",
        name="Thick Fog",
        description_template=(
            "A dense fog rolls in, reducing visibility to a few paces. "
            "Characters may get lost, overhear things they shouldn't, or "
            "lose track of one another."
        ),
        base_probability=0.035,
        phase_weights={"early": 0.8, "mid": 1.0, "late": 1.3, "climax": 0.5},
        cooldown=3,
        incompatible_with=("sudden_storm", "heat_wave"),
    ),
    NarrativeTrope(
        trope_id="heat_wave",
        category="weather",
        name="Oppressive Heat",
        description_template=(
            "An oppressive, unusual heat settles over the area. Tempers "
            "fray, energy wanes, and characters seek shade or water. "
            "The discomfort heightens existing tensions."
        ),
        base_probability=0.03,
        phase_weights={"early": 0.5, "mid": 1.0, "late": 1.2, "climax": 0.7},
        cooldown=4,
        incompatible_with=("sudden_storm", "thick_fog"),
    ),

    # ── Discovery ────────────────────────────────────────────────────────
    NarrativeTrope(
        trope_id="hidden_object",
        category="discovery",
        name="Hidden Discovery",
        description_template=(
            "A character stumbles upon something hidden or forgotten — "
            "a letter, an object, a doorway, a clue. Whatever it is, "
            "it reframes something they thought they knew."
        ),
        base_probability=0.045,
        phase_weights={"early": 0.6, "mid": 1.4, "late": 1.2, "climax": 0.8},
        visibility="local",
        cooldown=3,
    ),
    NarrativeTrope(
        trope_id="overheard_secret",
        category="discovery",
        name="Overheard Secret",
        description_template=(
            "A character accidentally overhears a conversation, confession, "
            "or piece of information not meant for them. This new knowledge "
            "creates a dilemma."
        ),
        base_probability=0.04,
        phase_weights={"early": 0.3, "mid": 1.3, "late": 1.5, "climax": 0.6},
        visibility="local",
        cooldown=3,
        incompatible_with=("hidden_object",),
    ),
    NarrativeTrope(
        trope_id="lost_item",
        category="discovery",
        name="Lost Possession",
        description_template=(
            "An important possession goes missing — stolen, misplaced, "
            "or broken. Its absence forces a character to act, confess, "
            "or seek help."
        ),
        base_probability=0.035,
        phase_weights={"early": 0.8, "mid": 1.2, "late": 1.0, "climax": 0.5},
        visibility="local",
        cooldown=3,
    ),

    # ── Arrivals / Departures ────────────────────────────────────────────
    NarrativeTrope(
        trope_id="stranger_arrives",
        category="arrival",
        name="Unexpected Stranger",
        description_template=(
            "An unexpected person arrives on the scene — a stranger, "
            "a long-absent acquaintance, or a figure of authority. Their "
            "presence disrupts the status quo."
        ),
        base_probability=0.035,
        phase_weights={"early": 1.0, "mid": 1.3, "late": 0.8, "climax": 0.4},
        cooldown=4,
        incompatible_with=("messenger",),
    ),
    NarrativeTrope(
        trope_id="messenger",
        category="arrival",
        name="Message Arrives",
        description_template=(
            "A message arrives — a letter, a phone call, a knock at the "
            "door. It carries news that changes the situation: an "
            "invitation, a warning, a revelation, or a demand."
        ),
        base_probability=0.045,
        phase_weights={"early": 0.7, "mid": 1.2, "late": 1.4, "climax": 0.8},
        cooldown=3,
        incompatible_with=("stranger_arrives",),
    ),
    NarrativeTrope(
        trope_id="forced_departure",
        category="arrival",
        name="Forced Departure",
        description_template=(
            "Circumstances force a character to leave — an obligation, "
            "a threat, or an emergency elsewhere. The remaining characters "
            "must continue without them, at least for now."
        ),
        base_probability=0.03,
        phase_weights={"early": 0.3, "mid": 0.8, "late": 1.5, "climax": 1.3},
        cooldown=4,
    ),

    # ── Environmental Disruption ─────────────────────────────────────────
    NarrativeTrope(
        trope_id="power_outage",
        category="disruption",
        name="Power Outage",
        description_template=(
            "The lights go out, devices die, or the usual means of "
            "communication and comfort fail. Characters are thrown into "
            "darkness, silence, or isolation."
        ),
        base_probability=0.03,
        phase_weights={"early": 0.4, "mid": 1.0, "late": 1.6, "climax": 1.0},
        cooldown=4,
    ),
    NarrativeTrope(
        trope_id="blocked_path",
        category="disruption",
        name="Blocked Path",
        description_template=(
            "A route, passage, or exit becomes impassable — a fallen tree, "
            "a locked gate, a collapsed bridge. Characters are forced to "
            "stay, find another way, or work together to clear the obstacle."
        ),
        base_probability=0.035,
        phase_weights={"early": 0.5, "mid": 1.3, "late": 1.2, "climax": 0.7},
        cooldown=4,
        incompatible_with=("forced_departure",),
    ),
    NarrativeTrope(
        trope_id="nearby_fire",
        category="disruption",
        name="Fire Nearby",
        description_template=(
            "A fire breaks out nearby — a building, a field, a hearth "
            "out of control. It creates urgency, forces evacuation, or "
            "draws characters together."
        ),
        base_probability=0.025,
        phase_weights={"early": 0.3, "mid": 0.8, "late": 1.4, "climax": 1.5},
        cooldown=5,
    ),

    # ── Social / Community ───────────────────────────────────────────────
    NarrativeTrope(
        trope_id="public_announcement",
        category="social",
        name="Public Announcement",
        description_template=(
            "A public proclamation, broadcast, or announcement is made "
            "that affects everyone — a new rule, a revelation, a reward, "
            "or a warning."
        ),
        base_probability=0.03,
        phase_weights={"early": 0.6, "mid": 1.0, "late": 1.3, "climax": 1.0},
        cooldown=4,
    ),
    NarrativeTrope(
        trope_id="rumor_spreads",
        category="social",
        name="Rumor Spreads",
        description_template=(
            "A rumor about one of the characters begins to circulate. "
            "It may be true, half-true, or entirely false, but people "
            "are talking and it changes how others see the character."
        ),
        base_probability=0.04,
        phase_weights={"early": 0.5, "mid": 1.4, "late": 1.2, "climax": 0.6},
        cooldown=3,
        incompatible_with=("public_announcement",),
    ),

    # ── Time Pressure ────────────────────────────────────────────────────
    NarrativeTrope(
        trope_id="deadline_looms",
        category="pressure",
        name="Deadline Looms",
        description_template=(
            "A deadline or ticking clock suddenly becomes urgent — "
            "a decision must be made, an opportunity is about to close, "
            "or time is running out for something important."
        ),
        base_probability=0.04,
        phase_weights={"early": 0.2, "mid": 0.8, "late": 1.6, "climax": 1.4},
        cooldown=4,
    ),
    NarrativeTrope(
        trope_id="time_skip",
        category="pressure",
        name="Time Passes",
        description_template=(
            "A stretch of time passes — hours, a night, a day. When "
            "the narrative resumes, the situation has shifted subtly. "
            "Characters have had time to think (or stew)."
        ),
        base_probability=0.035,
        phase_weights={"early": 0.6, "mid": 1.2, "late": 1.0, "climax": 0.3},
        cooldown=4,
        incompatible_with=("deadline_looms",),
    ),

    # ── Atmosphere / Omen ────────────────────────────────────────────────
    NarrativeTrope(
        trope_id="bad_omen",
        category="atmosphere",
        name="Bad Omen",
        description_template=(
            "Something unsettling happens — animals flee, a mirror "
            "cracks, an eerie sound echoes, or the wind changes. "
            "It's a small thing, but it sets characters on edge."
        ),
        base_probability=0.035,
        phase_weights={"early": 1.2, "mid": 1.0, "late": 1.3, "climax": 0.8},
        cooldown=3,
    ),
    NarrativeTrope(
        trope_id="moment_of_beauty",
        category="atmosphere",
        name="Moment of Beauty",
        description_template=(
            "An unexpected moment of beauty or peace interrupts the "
            "tension — a sunset, birdsong, a child laughing, flowers "
            "blooming. It gives characters a beat to reflect."
        ),
        base_probability=0.03,
        phase_weights={"early": 1.0, "mid": 1.2, "late": 0.8, "climax": 0.4},
        cooldown=3,
        incompatible_with=("bad_omen",),
    ),
    NarrativeTrope(
        trope_id="deja_vu",
        category="atmosphere",
        name="Déjà Vu",
        description_template=(
            "Something eerily familiar occurs — a repeated phrase, a "
            "mirrored situation, a place that looks just like another. "
            "It triggers reflection or unease."
        ),
        base_probability=0.025,
        phase_weights={"early": 0.3, "mid": 1.0, "late": 1.4, "climax": 1.2},
        cooldown=4,
    ),
]

# Quick lookup by trope_id
TROPE_INDEX: Dict[str, NarrativeTrope] = {t.trope_id: t for t in TROPE_CATALOG}


# ---------------------------------------------------------------------------
# Phase helper
# ---------------------------------------------------------------------------

def _current_phase(turn: int, max_turns: int) -> str:
    """Map the current turn to a narrative phase label."""
    progress = turn / max(max_turns, 1)
    if progress <= 0.25:
        return "early"
    if progress <= 0.60:
        return "mid"
    if progress <= 0.85:
        return "late"
    return "climax"


# ---------------------------------------------------------------------------
# Trigger engine
# ---------------------------------------------------------------------------

@dataclass
class TropeTracker:
    """Tracks trigger history and enforces cooldowns / caps.

    Instantiated once per WorldController simulation.
    """

    max_turns: int
    max_events_per_sim: int = 3  # hard cap on total events per simulation
    global_cooldown: int = 2     # min turns between ANY two events

    # ── internal state ──
    triggered: Dict[str, int] = field(default_factory=dict)
    #   trope_id → turn it was triggered
    _last_event_turn: int = 0
    _total_triggered: int = 0

    def roll(self, turn: int) -> Optional[NarrativeTrope]:
        """Probabilistically select a trope to trigger this turn.

        Returns the chosen NarrativeTrope or None.
        """
        # Hard cap
        if self._total_triggered >= self.max_events_per_sim:
            return None

        # Global cooldown
        if turn - self._last_event_turn < self.global_cooldown:
            return None

        phase = _current_phase(turn, self.max_turns)
        eligible = self._eligible_tropes(turn, phase)

        if not eligible:
            return None

        # Roll independently for each eligible trope, pick first hit
        # (shuffle to avoid positional bias)
        random.shuffle(eligible)
        for trope, adjusted_prob in eligible:
            if random.random() < adjusted_prob:
                return trope

        return None

    def record_trigger(self, trope: NarrativeTrope, turn: int) -> None:
        """Record that *trope* fired at *turn*."""
        self.triggered[trope.trope_id] = turn
        self._last_event_turn = turn
        self._total_triggered += 1

    # -------------------------------------------------------------------
    # Internals
    # -------------------------------------------------------------------

    def _eligible_tropes(
        self, turn: int, phase: str
    ) -> List[Tuple[NarrativeTrope, float]]:
        """Return (trope, adjusted_probability) pairs for all eligible tropes."""
        results: List[Tuple[NarrativeTrope, float]] = []
        for trope in TROPE_CATALOG:
            # Already hit its per-sim cap?
            fire_count = sum(
                1 for tid in self.triggered if tid == trope.trope_id
            )
            if fire_count >= trope.max_per_sim:
                continue

            # Per-trope cooldown
            last_turn = self.triggered.get(trope.trope_id, -999)
            if turn - last_turn < trope.cooldown:
                continue

            # Incompatibility: skip if any incompatible trope already fired
            if any(i in self.triggered for i in trope.incompatible_with):
                continue

            # Phase-adjusted probability
            phase_mult = trope.phase_weights.get(phase, 1.0)
            adjusted = trope.base_probability * phase_mult
            results.append((trope, adjusted))

        return results
