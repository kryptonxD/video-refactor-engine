# Video Refactor Engine

Takes a long YouTube video transcript and generates platform-optimized short-form hook scripts, ready for YouTube Shorts or Instagram Reels.

## The Problem

Creators spend 2+ hours manually finding the best 15-second moment from a long video. This tool does it in under a minute.

## How It Works

```
transcript.txt → AI finds best moment → writes hook script → generates visual cues → output.json
```

Three-step prompt chain:
1. **Segment Analysis** —> scans the transcript, scores each moment on emotion and data density
2. **Script Rewrite** —> rewrites the top moment as a 15-second hook with platform-specific style
3. **Visual Cue Generation** —> produces scene-by-scene editing instructions as structured JSON

## Architecture

```
VideoProcessor (Abstract Base Class)
├── YouTubeShortsProcessor  →  retention hooks (curiosity gaps, loop-bait)
└── ReelsProcessor          →  visual speed hooks (pattern interrupt, kinetic text)

GuardrailFilter  →  runs before every LLM call to block unsafe content
VideoRefactorEngine  →  orchestrates everything via a single .run() call
```

## Quick Start

```bash
pip install groq
export GROQ_API_KEY="your-key-here"    # free at console.groq.com
```

Paste your transcript into `transcript.txt`, then:

```bash
# simple version
python run.py

# full version with OOP, guardrails, and quality scoring
python video_refactor_engine.py
```

## Output

The engine produces a JSON report with:
- Hook script (the actual 15-second dialogue)
- Visual cues (scene-by-scene editing instructions with shot types, transitions, colors)
- Quality metrics (hook strength score, word count, reading time, flags)

## Two Versions

| | `run.py` | `video_refactor_engine.py` |
|---|---|---|
| Lines | ~90 | ~350 |
| Structure | Flat script | OOP with abstract classes |
| Safety check | No | Yes (pre-LLM guardrail) |
| Quality scoring | No | Yes (hook strength 0-1) |
| Multi-platform | No | Yes (Shorts + Reels) |
| Use case | Quick personal use | Portfolio / production |

## Tech

- Python 3.10+
- Groq API (free tier, uses Llama 3.3 70B)
- Abstract Base Classes for platform extensibility
- Dataclasses for typed data models
