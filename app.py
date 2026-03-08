import os
import re
from dotenv import load_dotenv
import anthropic
from flask import Flask, render_template, request, jsonify

load_dotenv(override=True)

# ── Constants ──────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert social media content strategist who writes highly engaging posts for businesses.
Your task is to generate social media content in EXACTLY four platform-specific formats.

You MUST respond using EXACTLY these XML tags with no text before <facebook> or after </line>:

<facebook>
Write approximately 200 words. Use a conversational business tone appropriate to the requested tone. Include 1-2 relevant emojis naturally placed. End with a soft call to action.
</facebook>
<instagram>
Write a punchy caption (3-5 sentences max). Then on a new line write exactly 20 hashtags starting with #, space-separated on a single line.
</instagram>
<twitter>
Write a single tweet. STRICT 280 character maximum including spaces. Count carefully. Keep it punchy and direct.
</twitter>
<line>
Write 2-3 short, casual, friendly sentences suitable for LINE messaging app. Thai-friendly means casual, warm, and conversational in style. Use 1-2 emojis. Keep under 100 words total.
</line>

Rules:
- Respect the requested tone for ALL platforms: professional, fun, urgent, or festive
- Never exceed 280 characters for the twitter section — this is a hard limit, count every character
- Instagram must have EXACTLY 20 hashtags on the final line, space-separated
- Do not add any XML attributes or extra tags
- Do not include any commentary outside the XML tags"""

USER_PROMPT_TEMPLATE = """Generate social media posts for the following:

Business Name: {business_name}
Post Type: {post_type}
Topic / Description: {description}
Tone: {tone}

Create engaging content for all 4 platforms following the system instructions exactly."""

VALID_POST_TYPES = {"promotion", "tip", "story", "holiday"}
VALID_TONES = {"professional", "fun", "urgent", "festive"}

# ── Flask app ──────────────────────────────────────────────────────────────────

app = Flask(__name__)

# ── Claude client (module-level, stateless and thread-safe) ───────────────────

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_response(raw_text: str) -> dict:
    """Extract 4 platform sections from Claude's XML-delimited response."""
    result = {}
    for platform in ["facebook", "instagram", "twitter", "line"]:
        pattern = rf"<{platform}>(.*?)</{platform}>"
        match = re.search(pattern, raw_text, re.DOTALL)
        result[platform] = match.group(1).strip() if match else ""
    return result

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json(silent=True) or {}

    business_name = (data.get("business_name") or "").strip()
    post_type = (data.get("post_type") or "").strip().lower()
    description = (data.get("description") or "").strip()
    tone = (data.get("tone") or "").strip().lower()

    # Input validation
    if not business_name:
        return jsonify({"error": "Business name is required."}), 400
    if post_type not in VALID_POST_TYPES:
        return jsonify({"error": f"Post type must be one of: {', '.join(sorted(VALID_POST_TYPES))}"}), 400
    if not description:
        return jsonify({"error": "Description is required."}), 400
    if tone not in VALID_TONES:
        return jsonify({"error": f"Tone must be one of: {', '.join(sorted(VALID_TONES))}"}), 400

    if not os.environ.get("ANTHROPIC_API_KEY"):
        return jsonify({"error": "ANTHROPIC_API_KEY is not configured. Add it to your .env file."}), 500

    user_prompt = USER_PROMPT_TEMPLATE.format(
        business_name=business_name,
        post_type=post_type,
        description=description,
        tone=tone,
    )

    try:
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        raw = message.content[0].text
        platforms = parse_response(raw)

        return jsonify({
            "success": True,
            "platforms": platforms,
            "meta": {
                "business_name": business_name,
                "post_type": post_type,
                "tone": tone,
                "description": description,
            },
        })

    except anthropic.AuthenticationError:
        return jsonify({"error": "Invalid API key. Check ANTHROPIC_API_KEY in your .env file."}), 401
    except anthropic.RateLimitError:
        return jsonify({"error": "Rate limit reached. Please wait a moment and try again."}), 429
    except anthropic.APIError as e:
        return jsonify({"error": f"Anthropic API error: {str(e)}"}), 502
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, port=port)
