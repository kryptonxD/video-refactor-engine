"""
Video Refactor Engine
---------------------
Takes a long-form YouTube transcript and generates short-form hook scripts
(YouTube Shorts / Instagram Reels) using LLM prompt chaining via Groq.

Saves time for creators who'd otherwise spend hours manually finding
the best 15-second clip from a long video.

Setup:
    pip install groq
    export GROQ_API_KEY="your-key-here"
    python video_refactor_engine.py
"""

import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from groq import Groq


# --- Data models ---

class Platform(str, Enum):
    YOUTUBE_SHORTS = "youtube_shorts"
    INSTAGRAM_REELS = "instagram_reels"


class HookStyle(str, Enum):
    RETENTION = "retention"        # youtube: curiosity gaps, loop endings
    VISUAL_SPEED = "visual_speed"  # reels: fast cuts, kinetic text


@dataclass
class TranscriptSegment:
    """One scored slice of the original transcript."""
    start_sec: float
    end_sec: float
    text: str
    emotion_score: float       # 0-1
    data_density_score: float  # 0-1

    @property
    def composite_score(self) -> float:
        # emotion matters a bit more than raw data for virality
        return round(self.emotion_score * 0.6 + self.data_density_score * 0.4, 3)


@dataclass
class HookPackage:
    """Everything needed to produce one short-form clip."""
    platform: Platform
    hook_style: HookStyle
    source_segment: TranscriptSegment
    hook_script: str
    visual_cues: dict[str, Any]
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    flagged_by_guardrail: bool = False
    guardrail_reason: str = ""


# --- Safety layer ---

class GuardrailFilter:
    """
    Checks text BEFORE it goes to the LLM so we don't waste tokens
    on stuff that'll get blocked anyway. Keeps an audit trail for
    anything that gets flagged.
    """

    BLOCKED_PATTERNS = [
        r"\b(harm|kill|suicide|self.harm)\b",
        r"\b(hate speech|slur)\b",
        r"\b(explicit|nsfw|adult content)\b",
    ]

    SENSITIVE_WORDS = [
        "misinformation", "conspiracy", "medical advice",
        "financial advice", "political propaganda",
    ]

    def __init__(self):
        self._patterns = [re.compile(p, re.IGNORECASE) for p in self.BLOCKED_PATTERNS]

    def check(self, text: str) -> tuple[bool, str]:
        """Returns (is_safe, reason). If not safe, caller should skip LLM."""
        for pat in self._patterns:
            if pat.search(text):
                return False, f"Blocked pattern: '{pat.pattern}'"

        lowered = text.lower()
        for word in self.SENSITIVE_WORDS:
            if word in lowered:
                return False, f"Sensitive keyword: '{word}'"

        return True, ""


# --- Base processor (abstract) ---

class VideoProcessor(ABC):
    """
    Each platform gets its own subclass. The base handles:
    - LLM calls (with guardrail)
    - the 3-step prompt chain
    - JSON parsing and quality scoring

    Subclasses just define the platform-specific prompts.
    """

    MODEL = "llama-3.3-70b-versatile"
    MAX_TOKENS = 500

    def __init__(self, api_key: str):
        self._client = Groq(api_key=api_key)
        self._guardrail = GuardrailFilter()

    @property
    @abstractmethod
    def platform(self) -> Platform: ...

    @property
    @abstractmethod
    def hook_style(self) -> HookStyle: ...

    @abstractmethod
    def build_segmentation_prompt(self, transcript: str) -> str: ...

    @abstractmethod
    def build_script_prompt(self, segment: TranscriptSegment) -> str: ...

    @abstractmethod
    def build_visual_cue_prompt(self, hook_script: str) -> str: ...

    def _call_llm(self, prompt: str) -> str:
        """Run guardrail, then hit the Groq API."""
        is_safe, reason = self._guardrail.check(prompt)
        if not is_safe:
            raise ValueError(f"[Guardrail BLOCKED] {reason}")

        resp = self._client.chat.completions.create(
            model=self.MODEL,
            messages=[
                {"role": "system", "content": (
                    "You are a short-form video strategist. "
                    "Respond in valid JSON when asked. "
                    "Keep language brand-safe."
                )},
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.MAX_TOKENS,
        )
        return resp.choices[0].message.content.strip()

    def process(self, transcript: str, top_n: int = 1) -> list[HookPackage]:
        """
        The main 3-step chain:
        1. Find the best segment in the transcript
        2. Rewrite it as a hook script
        3. Generate visual editing cues
        """
        print(f"  [{self.platform.value}] Step 1/3 — finding best segment...")
        raw_segments = self._call_llm(self.build_segmentation_prompt(transcript))
        segments = self._parse_segments(raw_segments)
        ranked = sorted(segments, key=lambda s: s.composite_score, reverse=True)[:top_n]

        results: list[HookPackage] = []

        for i, seg in enumerate(ranked, 1):
            print(f"  Segment #{i} — composite score: {seg.composite_score}")

            # check segment text itself before spending more tokens
            safe, reason = self._guardrail.check(seg.text)
            if not safe:
                results.append(HookPackage(
                    platform=self.platform, hook_style=self.hook_style,
                    source_segment=seg, hook_script="[BLOCKED]",
                    visual_cues={}, flagged_by_guardrail=True,
                    guardrail_reason=reason,
                ))
                continue

            print(f"  [{self.platform.value}] Step 2/3 — writing hook script...")
            time.sleep(3)  # rate limit buffer
            hook_script = self._call_llm(self.build_script_prompt(seg))

            print(f"  [{self.platform.value}] Step 3/3 — generating visual cues...")
            time.sleep(3)
            raw_cues = self._call_llm(self.build_visual_cue_prompt(hook_script))
            visual_cues = self._parse_json_safe(raw_cues)

            results.append(HookPackage(
                platform=self.platform,
                hook_style=self.hook_style,
                source_segment=seg,
                hook_script=hook_script,
                visual_cues=visual_cues,
                quality_metrics=self._score_quality(seg, hook_script, visual_cues),
            ))

        return results

    # -- helpers --

    @staticmethod
    def _parse_segments(raw: str) -> list[TranscriptSegment]:
        data = VideoProcessor._parse_json_safe(raw)
        if isinstance(data, dict):
            data = data.get("segments", [data])

        segments = []
        for item in data:
            try:
                segments.append(TranscriptSegment(
                    start_sec=float(item.get("start_sec", 0)),
                    end_sec=float(item.get("end_sec", 15)),
                    text=str(item.get("text", "")),
                    emotion_score=float(item.get("emotion_score", 0.5)),
                    data_density_score=float(item.get("data_density_score", 0.5)),
                ))
            except (TypeError, ValueError, AttributeError):
                continue

        # fallback so we never return empty
        if not segments:
            segments.append(TranscriptSegment(
                start_sec=0, end_sec=15, text=raw[:200],
                emotion_score=0.5, data_density_score=0.5,
            ))
        return segments

    @staticmethod
    def _parse_json_safe(text: str) -> Any:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return {"raw": cleaned}

    @staticmethod
    def _score_quality(seg: TranscriptSegment, script: str, cues: dict) -> dict:
        """Quick quality scorecard — useful for PMs to compare hooks."""
        words = len(script.split())
        num_scenes = len(cues.get("scenes", [])) if isinstance(cues, dict) else 0

        hook_strength = round(
            seg.composite_score * 0.5
            + min(num_scenes / 5, 1.0) * 0.3
            + (1 - abs(words - 38) / 38) * 0.2,
            3
        )

        return {
            "composite_segment_score": seg.composite_score,
            "emotion_score": seg.emotion_score,
            "data_density_score": seg.data_density_score,
            "script_word_count": words,
            "reading_time_seconds": round(words / 2.5, 1),
            "visual_cue_density": num_scenes,
            "estimated_hook_strength": hook_strength,
            "flags": {
                "over_length": words > 50,
                "under_length": words < 20,
                "missing_cues": num_scenes == 0,
            },
        }


# --- YouTube Shorts (retention-focused) ---

class YouTubeShortsProcessor(VideoProcessor):
    """
    Optimized for YouTube's replay/retention signals.
    Opens with curiosity gap, ends with loop-bait.
    """

    @property
    def platform(self) -> Platform:
        return Platform.YOUTUBE_SHORTS

    @property
    def hook_style(self) -> HookStyle:
        return HookStyle.RETENTION

    def build_segmentation_prompt(self, transcript: str) -> str:
        return f"""Analyze this YouTube transcript. Find the single best 15-second
moment for a YouTube Short.

Return ONLY a JSON array:
[{{"start_sec": 10.0, "end_sec": 25.0, "text": "exact text",
   "emotion_score": 0.9, "data_density_score": 0.8}}]

emotion_score: curiosity, surprise, excitement (0-1)
data_density_score: stats, facts, bold claims (0-1)

Transcript:
{transcript}"""

    def build_script_prompt(self, segment: TranscriptSegment) -> str:
        return f"""Rewrite this as a 15-second YouTube Shorts hook.

Style: RETENTION HOOK
- Open with a curiosity gap or bold claim (max 8 words)
- Deliver core insight in plain language
- End with loop-bait that makes people replay
- Max 38 words, no hashtags, no emojis

Source: {segment.text}

Return ONLY the script text."""

    def build_visual_cue_prompt(self, hook_script: str) -> str:
        return f"""Create editing instructions for this YouTube Shorts hook.

Return ONLY valid JSON:
{{"aspect_ratio": "9:16", "duration_seconds": 15,
  "scenes": [
    {{"scene_number": 1, "start_sec": 0, "end_sec": 3,
      "shot_type": "text-overlay", "visual_description": "...",
      "text_overlay": "...", "transition": "cut"}},
    {{"scene_number": 2, "start_sec": 3, "end_sec": 10,
      "shot_type": "b-roll", "visual_description": "...",
      "text_overlay": "...", "transition": "zoom-in"}},
    {{"scene_number": 3, "start_sec": 10, "end_sec": 15,
      "shot_type": "close-up", "visual_description": "...",
      "text_overlay": "...", "transition": "fade"}}],
  "color_palette": ["#0A0A0A", "#FF4500", "#FFFFFF"],
  "font_style": "bold-sans", "audio_cue": "tense"}}

Hook script: {hook_script}"""


# --- Instagram Reels (visual-speed focused) ---

class ReelsProcessor(VideoProcessor):
    """
    Optimized for Instagram's engagement signals.
    Pattern-interrupt opener, kinetic text, emotional payoff.
    """

    @property
    def platform(self) -> Platform:
        return Platform.INSTAGRAM_REELS

    @property
    def hook_style(self) -> HookStyle:
        return HookStyle.VISUAL_SPEED

    def build_segmentation_prompt(self, transcript: str) -> str:
        return f"""Analyze this transcript for the best Instagram Reel moment.

Return ONLY a JSON array:
[{{"start_sec": 10.0, "end_sec": 25.0, "text": "exact text",
   "emotion_score": 0.9, "data_density_score": 0.8}}]

emotion_score: relatable, shocking, funny (0-1)
data_density_score: punchy stat or quotable line (0-1)

Transcript:
{transcript}"""

    def build_script_prompt(self, segment: TranscriptSegment) -> str:
        return f"""Rewrite this as a 15-second Instagram Reels hook.

Style: VISUAL SPEED
- Open with pattern-interrupt (max 6 words)
- Short punchy sentences only
- End with emotional payoff
- Max 38 words, no hashtags, no emojis

Source: {segment.text}

Return ONLY the script text."""

    def build_visual_cue_prompt(self, hook_script: str) -> str:
        return f"""Create editing instructions for this Instagram Reels hook.

Return ONLY valid JSON:
{{"aspect_ratio": "9:16", "duration_seconds": 15,
  "scenes": [
    {{"scene_number": 1, "start_sec": 0, "end_sec": 3,
      "shot_type": "extreme-close-up", "visual_description": "...",
      "text_overlay": "...", "transition": "hard-cut"}},
    {{"scene_number": 2, "start_sec": 3, "end_sec": 8,
      "shot_type": "kinetic-text", "visual_description": "...",
      "text_overlay": "...", "transition": "whip-pan"}},
    {{"scene_number": 3, "start_sec": 8, "end_sec": 15,
      "shot_type": "reaction", "visual_description": "...",
      "text_overlay": "...", "transition": "zoom-punch"}}],
  "color_palette": ["#1A1A2E", "#E94560", "#F5F5F5"],
  "font_style": "bold-condensed", "audio_cue": "bass-drop"}}

Hook script: {hook_script}"""


# --- Engine (ties everything together) ---

class VideoRefactorEngine:
    """
    The main entry point. Pass a transcript, pick platforms,
    get back structured hook packages.

    Usage:
        engine = VideoRefactorEngine(api_key="gsk_...")
        packages = engine.run(transcript, platforms=[Platform.YOUTUBE_SHORTS])
    """

    PROCESSORS = {
        Platform.YOUTUBE_SHORTS: YouTubeShortsProcessor,
        Platform.INSTAGRAM_REELS: ReelsProcessor,
    }

    def __init__(self, api_key: str):
        self.api_key = api_key

    def run(self, transcript: str, platforms=None, top_n: int = 1) -> list[HookPackage]:
        if platforms is None:
            platforms = list(Platform)

        all_hooks: list[HookPackage] = []
        for plat in platforms:
            processor = self.PROCESSORS[plat](api_key=self.api_key)
            hooks = processor.process(transcript, top_n=top_n)
            all_hooks.extend(hooks)
            time.sleep(3)

        return all_hooks

    @staticmethod
    def to_json_report(packages: list[HookPackage], indent: int = 2) -> str:
        report = {
            "engine_version": "0.2.0",
            "hooks_generated": len(packages),
            "results": [{
                "platform": p.platform.value,
                "hook_style": p.hook_style.value,
                "flagged": p.flagged_by_guardrail,
                "flag_reason": p.guardrail_reason,
                "source_segment": {
                    "start_sec": p.source_segment.start_sec,
                    "end_sec": p.source_segment.end_sec,
                    "text_preview": p.source_segment.text[:120] + "...",
                    "composite_score": p.source_segment.composite_score,
                },
                "hook_script": p.hook_script,
                "visual_cues": p.visual_cues,
                "quality_metrics": p.quality_metrics,
            } for p in packages],
        }
        return json.dumps(report, indent=indent)


# --- main ---

SAMPLE_TRANSCRIPT = """
[0:00] Welcome back. Today we're talking about why 78% of startup founders
burn out before Series A — and it's not what you think.

[0:10] I interviewed 200 founders last year. The number one killer wasn't
funding or competition. It was checking Slack before 9 AM — correlated
with 3x higher burnout.

[0:25] Founders who scaled past $10M almost all had a "no phone first hour"
rule. They called it their profit hour.

[0:40] A 2023 Harvard study found that delayed digital engagement increases
creative output by 34% and reduces cortisol spikes.

[0:55] So if you're grinding 16-hour days and not moving the needle — start
by protecting your first 60 minutes. Your revenue depends on it.
"""


def main():
    print("=" * 55)
    print("  Video Refactor Engine v0.2")
    print("=" * 55)

    # load API key from environment (never hardcode it)
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("\nNo GROQ_API_KEY found in environment.")
        print("Set it with: export GROQ_API_KEY='gsk_your_key_here'")
        print("Or on Windows: set GROQ_API_KEY=gsk_your_key_here")
        return

    # load transcript
    try:
        with open("transcript.txt", "r", encoding="utf-8") as f:
            full_text = f.read()
        transcript = full_text[:3000]  # keep under Groq's free tier limit
        print(f"\nLoaded transcript.txt ({len(full_text)} chars, using first 3000)")
    except FileNotFoundError:
        transcript = SAMPLE_TRANSCRIPT
        print("\nNo transcript.txt found, using built-in sample.")

    # pick platform
    print("\nPlatform options:")
    print("  1 — YouTube Shorts")
    print("  2 — Instagram Reels")
    print("  3 — Both")
    choice = input("\nChoice (1/2/3): ").strip()

    if choice == "1":
        platforms = [Platform.YOUTUBE_SHORTS]
    elif choice == "2":
        platforms = [Platform.INSTAGRAM_REELS]
    else:
        platforms = [Platform.YOUTUBE_SHORTS, Platform.INSTAGRAM_REELS]

    # run the engine
    print("\nRunning...\n")
    engine = VideoRefactorEngine(api_key=api_key)
    packages = engine.run(transcript=transcript, platforms=platforms, top_n=1)

    # save report
    report = VideoRefactorEngine.to_json_report(packages)
    with open("output.json", "w", encoding="utf-8") as f:
        f.write(report)

    # print results
    print("\n" + "=" * 55)
    for pkg in packages:
        print(f"\nPlatform : {pkg.platform.value}")
        print(f"Style    : {pkg.hook_style.value}")

        if pkg.flagged_by_guardrail:
            print(f"FLAGGED  : {pkg.guardrail_reason}")
        else:
            strength = pkg.quality_metrics.get("estimated_hook_strength", "n/a")
            print(f"Strength : {strength}")
            print(f"\n--- Hook Script ---\n{pkg.hook_script}\n")
            print(f"--- Visual Cues ---\n{json.dumps(pkg.visual_cues, indent=2)}")

    print(f"\nSaved to output.json")
    print("=" * 55)


if __name__ == "__main__":
    main()
