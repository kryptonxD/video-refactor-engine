"""
Simple version — reads a transcript and generates a viral hook script.
For the full OOP version with guardrails and quality scoring,
see video_refactor_engine.py
"""

import json
import os
import time
from groq import Groq


def ask_ai(client, prompt):
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
    )
    return resp.choices[0].message.content


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Set your API key first:")
        print("  export GROQ_API_KEY='gsk_your_key_here'")
        print("  (Windows: set GROQ_API_KEY=gsk_your_key_here)")
        return

    client = Groq(api_key=api_key)

    # load transcript
    print("Reading transcript.txt...")
    try:
        with open("transcript.txt", "r", encoding="utf-8") as f:
            full_text = f.read()
    except FileNotFoundError:
        print("Error: put your transcript in a file called transcript.txt")
        return

    transcript = full_text[:3000]
    print(f"Loaded {len(full_text)} chars (using first 3000)\n")

    # step 1 — find the best moment
    print("Step 1/3: Finding the best moment...")
    best_moment = ask_ai(client, f"""You are a viral content strategist.
The transcript may be in Hindi or English. Understand it fully.
Find the SINGLE best 15-second moment for a YouTube Short.

Give me: the best quote (translated to English if needed),
emotion score (0-10), data score (0-10), and timestamp.

Transcript:
{transcript}""")

    print(f"Done.\n{best_moment}\n")
    time.sleep(3)

    # step 2 — write the hook script
    print("Step 2/3: Writing hook script...")
    hook_script = ask_ai(client, f"""Based on this moment:
{best_moment}

Rewrite as a 15-second YouTube Shorts hook. English only.
- Shocking/curious first line (max 8 words)
- Key insight in the middle
- Loop-bait ending
- Under 40 words, no hashtags, no emojis

Return just the script.""")

    print(f"Done.\n{hook_script}\n")
    time.sleep(3)

    # step 3 — visual cues
    print("Step 3/3: Creating visual cues...")
    visual_cues = ask_ai(client, f"""Based on this hook script:
{hook_script}

Create video editing instructions as JSON with 3 scenes.
Each scene needs: time, what_to_show, text_on_screen, vibe.
Return only JSON.""")

    print(f"Done.\n{visual_cues}\n")

    # save output
    output = {
        "hook_script": hook_script,
        "visual_cues": visual_cues,
        "chars_used": min(3000, len(full_text)),
    }
    with open("output.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("=" * 40)
    print("All done! Results saved to output.json")
    print("=" * 40)


if __name__ == "__main__":
    main()
