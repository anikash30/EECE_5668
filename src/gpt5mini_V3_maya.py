"""
OpenAI Pure TBP Pipeline V3 — Maya Chen (GPT-5 mini)

RUN_PREFIX: gpt5mini_V3_maya
Structure: BASELINE -> SUMMARY -> REPLY -> MODIFYREPLY (separate calls)
Dataset: unchanged (50 sent emails per relationship, 3 scenarios)
Outputs: Atharva_SandBox/outputs/{baselines,checkpoints,results,cost_reports}/

Note: GPT-5 family rejects custom temperature; keep model guard.
"""

from __future__ import annotations

import os
import re
import json
import time
import random
import csv
from typing import Any, Dict, List, Tuple

from openai import OpenAI
from tbp_cost_analyzer import CostTracker


# =============================================================================
# CONFIG
# =============================================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
if not OPENAI_API_KEY:
    raise RuntimeError(
        "Missing OPENAI_API_KEY env var.\n"
        "Windows CMD: set OPENAI_API_KEY=YOUR_KEY\n"
        "PowerShell: $env:OPENAI_API_KEY='YOUR_KEY'\n"
        "macOS/Linux: export OPENAI_API_KEY=YOUR_KEY\n"
    )

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini").strip()
client = OpenAI(api_key=OPENAI_API_KEY)

_SANDBOX_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_OUTPUTS_ROOT = os.path.join(_SANDBOX_ROOT, "outputs")
_RESULTS_DIR = os.path.join(_OUTPUTS_ROOT, "results")
_CHECKPOINTS_DIR = os.path.join(_OUTPUTS_ROOT, "checkpoints")
_BASELINES_DIR = os.path.join(_OUTPUTS_ROOT, "baselines")
_COST_REPORTS_DIR = os.path.join(_OUTPUTS_ROOT, "cost_reports")
for _odir in (_RESULTS_DIR, _CHECKPOINTS_DIR, _BASELINES_DIR, _COST_REPORTS_DIR):
    os.makedirs(_odir, exist_ok=True)

RUN_PREFIX = "gpt5mini_V3_maya"

CHECKPOINT_FILE = os.path.join(_CHECKPOINTS_DIR, f"{RUN_PREFIX}_checkpoint.json")
OUTPUT_JSON = os.path.join(_RESULTS_DIR, f"{RUN_PREFIX}_results.json")
OUTPUT_CSV = os.path.join(_RESULTS_DIR, f"{RUN_PREFIX}_results.csv")
BASELINE_JSON_TEMPLATE = os.path.join(_BASELINES_DIR, f"{RUN_PREFIX}_baseline_{{relationship_type}}.json")

CURRENT_SCENARIO_META = {"scenario_id": None, "subject": None, "call_type": None}
tracker = CostTracker(OPENAI_MODEL, output_dir=_COST_REPORTS_DIR, report_prefix=RUN_PREFIX)


# =============================================================================
# RELATIONSHIP TONE GUIDE (unchanged)
# =============================================================================

RELATIONSHIP_TONE_GUIDE = {
    "professional": {
        "style_name": "Professional / Work",
        "writing_style": (
            "Professional, concise, polite, structured, and action-oriented. "
            "Use clear business wording, avoid slang, confirm next steps, and maintain a respectful tone."
        ),
        "reply_length_hint": "3-4 sentences max",
    },
    "friend": {
        "style_name": "Friends",
        "writing_style": (
            "Casual, warm, natural, and friendly. "
            "Can sound relaxed and conversational, but should still be clear and helpful."
        ),
        "reply_length_hint": "2-4 sentences max",
    },
    "family": {
        "style_name": "Family",
        "writing_style": (
            "Warm, caring, respectful, and personal. "
            "Show empathy and closeness where appropriate while staying clear and natural."
        ),
        "reply_length_hint": "2-4 sentences max",
    },
}

RELATION_TO_TAG = {
    "professional": "Work/Professional",
    "friend": "Friends",
    "family": "Family",
}

ALLOWED_TAGS = [
    "Work/Professional",
    "Friends",
    "Family",
    "Financial/Billing",
    "Events/Invitations",
    "Notifications/Updates",
    "Unknown",
]


# =============================================================================
# BASELINE HISTORIES - 50 EMAILS EACH (unchanged)
# =============================================================================

PROFESSIONAL_SENT_HISTORY = [
    "Hi team, just finished the deck for Thursday's pitch. Taking a quick look through tonight and will share first thing tomorrow!",
    "Thanks for the quick turnaround on the revised numbers. Looks great — I'll fold them into the executive summary.",
    "Hey Priya, can we push our 1:1 to Thursday? Back-to-back client calls tomorrow and I want to give you real attention.",
    "Quick heads up — the vendor confirmed delivery for Monday. I'll circle back with tracking details once they share them.",
    "Thanks so much for flagging this! I'll loop in legal and get back to you by EOD Friday.",
    "Hi Marcus, I reviewed the contract redlines. Mostly fine, but section 4.2 needs another pass. Happy to jump on a quick call if useful.",
    "Team — reminder that the Q3 retro is at 2pm tomorrow. Come with one thing that worked and one thing we should change!",
    "Just confirmed with finance — budget is approved for the pilot. So exciting! Let's sync Wednesday to map out next steps.",
    "Hi Dr. Patel, thanks again for your time today. The framework you shared was incredibly helpful. I'll send a follow-up summary by Thursday.",
    "Hey Sam, the client loved your revisions! They want to see one more pass with the updated branding. Can you get me a draft by Monday?",
    "Quick note — I won't be at tomorrow's standup. Dentist appointment. Catch up with me after?",
    "Thanks for sending those benchmarks over. Really helpful context. I'll weave them into the board update.",
    "Hi Rachel, congrats on closing the Acme deal! Amazing work. Let's celebrate at the team lunch Friday.",
    "Team, the deployment window is now Saturday 8pm EST. Please plan accordingly and let me know if that creates any conflicts.",
    "Hi Eric, I pushed the initial draft to the shared drive. Would love your eyes on the positioning section before Friday.",
    "Hey Anita, quick question — are we aligned on the pricing tiers for the enterprise plan? I want to double-check before the board deck goes out.",
    "Thanks everyone for the thoughtful feedback in today's workshop. Lots to unpack. I'll send a recap with action items by EOD.",
    "Hi David, following up on our conversation — here's the proposal we discussed. Let me know if this matches what you had in mind.",
    "Just a heads up, the server maintenance is scheduled for Sunday 2am-4am. Everything should be back online well before Monday morning.",
    "Hey team! Just wrapped the client call and it went really well. They're moving forward with the expansion. Let's regroup Monday to plan.",
    "Hi Jordan, thanks for the detailed bug report. I reproduced the issue on my end and have a fix in review. Should deploy this afternoon.",
    "Congrats on the promotion, Nisha! So well deserved. Excited to see what you do with the new role.",
    "Hi Tom, I can join the 3pm call but may need to drop at 3:30 for another commitment. Hope that works!",
    "Quick update — we hit our onboarding goal for the quarter! Huge credit to the ops team for making it happen.",
    "Hey Leila, running 5 minutes late to the sync. Please start without me and I'll catch up.",
    "Thanks for sending the research deck. Some really interesting insights in there — I flagged a few points I'd like to discuss on Wednesday.",
    "Hi all, the new dashboard is live! Let me know if anything looks off and I'll get it patched quickly.",
    "Hey Chris, can you send me the latest org chart? Prepping for the leadership offsite and want to make sure I have names right.",
    "Hi Fatima, thanks for the introduction to the compliance team. Already set up a call for Tuesday.",
    "Team, please submit your Q4 OKRs by end of next week. Happy to review drafts if you want feedback first.",
    "Hey Noah, the client asked for a few small tweaks to the contract. Nothing major — I'll send the updated version tomorrow.",
    "Thanks for the quick review! One small thing — can we tighten the language in section 3? Feels slightly overwritten.",
    "Hi Sofia, amazing presentation today! The CEO specifically called out your slides. So proud of you.",
    "Hey Ali, quick one — do we have the final numbers for the landing page conversion test? Need them for the weekly update.",
    "Hi Priyanka, confirmed I can attend the stakeholder session on Thursday. Looking forward to it!",
    "Team, as a reminder, timesheet submissions are due by 5pm Friday. Please don't leave this to the last minute!",
    "Hey Raj, I reviewed the architecture doc. Solid overall. Left some comments on the scaling section.",
    "Hi Megan, thanks for your patience on the approval. Got the sign-off this morning. You're clear to move forward.",
    "Quick note — I'll be OOO next Wednesday for a team offsite. Please route urgent items to Jacob.",
    "Hey team, thanks for an amazing sprint! The velocity and quality both looked great. Go enjoy the long weekend!",
    "Hi Adrian, following up on my last email — did you have a chance to review the proposal? Happy to jump on a quick call to discuss.",
    "Hey Lila, the customer agreed to the terms. Moving forward with the SOW draft today!",
    "Hi Oliver, thanks for flagging the typo on the blog post. Updated and republished. Really appreciate you catching that!",
    "Team, the all-hands recording is now posted. Check the shared drive if you missed it live!",
    "Hey Sarah, I'll be your backup on the client call this Thursday. Send me the prep materials and I'll get up to speed.",
    "Hi Jamal, the positioning we discussed feels spot on. Let's lock it in for the launch deck.",
    "Quick question — are we still on for the 1:1 this afternoon? Happy to move it if your morning ran long.",
    "Hey everyone, just posted the Q3 retro notes in the team channel. Please add any additional thoughts you want to share!",
    "Hi Connor, thanks for the nudge. You're right that we need to tighten the timeline. I'll adjust and resend.",
    "Team, huge congrats on hitting the launch milestone. Genuinely impressive work. Let's ship!",
]

FRIEND_SENT_HISTORY = [
    "omg yes let's do brunch Saturday! I've been craving pancakes for like a week lol",
    "Hey!! How did the interview go?? Dying to hear!",
    "I can't believe you finally watched it! Told you it was good. Now you need to watch season 2 immediately",
    "Ugh today has been so long. Wine tonight? My place, 7ish?",
    "Happy birthday!!! 🎉 Hope today is everything you deserve and more",
    "Of course I'll help! Send me the dates and I'll block them off",
    "That dress is SO cute on you. You have to get it",
    "Running slightly late — about 10 mins out. Sorry!",
    "Did you see the group text? Everyone's in for Saturday. Should be so fun",
    "Just got home. Thanks for driving tonight, you're the best",
    "Hey, how are you feeling today? Thinking of you",
    "I literally cannot stop laughing at that meme you sent. DYING",
    "Okay so I finally tried that ramen place you recommended and WOW. You were right.",
    "Girl I'm so sorry I missed your call, was in a meeting. Free to chat now if you are!",
    "Let's do Thursday!! I'll book the reservation",
    "Guess who got the apartment??? ME. I'm freaking out (good freaking out)",
    "You look amazing in that pic, stop. Frame it.",
    "Ugh my plants are dying. Help. Are you around this weekend to give me a tour of yours?",
    "I'll pick up coffee on the way over — what do you want?",
    "Thanks for listening last night. I really needed that. Love you",
    "Did you end up going to that thing? How was it?",
    "OKAY the new season drops Friday and I am blocking my calendar",
    "That's such good news!!! I'm so happy for you",
    "Can you believe it's been a year already? Time is wild",
    "Just booked the flights!!! Can't wait for this trip",
    "Sorry I've been MIA this week. Totally swamped. Coffee next week?",
    "You were so right about that book. Finished it in two days",
    "Hey, any chance you're free Sunday afternoon? Could use a hang",
    "I'll be there at 8! Bringing wine and dessert",
    "I just saw the pic you posted — beautiful!!! Where was that?",
    "Not gonna lie, I'm a little nervous about tomorrow. Send good vibes 🙏",
    "Yesss let's plan it. I'm off the 15th through the 18th",
    "Hahaha your cat is iconic. Please send more pics of her being ridiculous",
    "Thanks for the rec! Going to try that trail this weekend",
    "Hey love, just checking in. How are you holding up?",
    "Wait wait wait — start from the beginning. What happened?",
    "I have SO much to tell you. Are you free tonight?",
    "Just dropped off the thing at your place! Check the porch",
    "You do NOT have to apologize, seriously. It's totally fine",
    "Can we reschedule to Sunday? Something came up but I don't want to cancel",
    "I literally snorted at your text. In public. Thanks for that",
    "Hey, bringing a friend tomorrow if that's okay — her name's Lena, she's awesome",
    "You'll crush it tomorrow. Seriously. You've got this",
    "Thank you for the birthday message!!! Made my whole day",
    "Just finished the hike — SO worth it. Photos coming",
    "Hey, do you still have that recipe for the banana bread? I want to make it this weekend",
    "I think we should finally book that trip. Like, for real this time",
    "Girl I'm dead. That was the funniest thing I've seen all week",
    "Hope work eases up soon. You deserve a break",
    "Let's catch up soon!! It's been way too long",
]

FAMILY_SENT_HISTORY = [
    "Hi Mom! Just got home. Safe and sound. Thanks for the leftovers 💛",
    "Dad, can you send me Grandma's lasagna recipe? Trying to make it this weekend",
    "Hey sis, how's the new job going?? Tell me everything",
    "Mom, saw your text — I'll call you tonight after 8. Love you",
    "Happy anniversary, Mom and Dad!! 30 years is amazing. So grateful for you both ❤️",
    "Hi Aunt Linda! Thanks so much for the birthday card. It made my day!",
    "Hey bro, are you still planning to come in for Thanksgiving? Need to know for meal planning",
    "Mom, don't worry — I got the form turned in on time. Promise",
    "Dad, happy to help set up the new router this weekend. I'll bring pizza",
    "Hi Grandma! Just thinking of you. Hope you're feeling good this week 💕",
    "Sis, your kids are the cutest. Please give them hugs from me",
    "Mom, I'll be home Friday around 6. So excited to see you both!",
    "Hey Dad, yes I remembered to change the oil. I'm a grown-up now, I swear 😂",
    "Can I bring anything for Sunday dinner? Happy to make a dessert",
    "Mom, tell Dad his text made me laugh out loud. He's hilarious",
    "Hi Uncle Ray! Thanks for the check-in. Things are going really well on my end",
    "Hey sis, I can babysit Saturday night if you guys want a date night. Just say the word",
    "Mom, don't stress about the flowers — I'll pick some up on the way",
    "Dad, I watched the game last night. That last quarter was brutal",
    "Grandma, thanks for the letter!! It was so sweet. I've already re-read it twice",
    "Mom, I'll stop by Sunday afternoon. Should I bring anything?",
    "Happy birthday, big brother!!! Hope you have the best day 🎂",
    "Hi Dad, I got the package — thank you! You didn't have to do that",
    "Sis, your Instagram pics from the trip are gorgeous. I need to know everything",
    "Mom, I love you. Just wanted to say it. Thanks for being you",
    "Hey cousin! Long time. How's grad school treating you?",
    "Dad, I know you're worried but I promise I'm taking care of myself. Eating veggies and everything",
    "Aunt Mei, thank you for the advice last week. You were right. I took your suggestion",
    "Hi Mom, quick question — what time is dinner on Saturday? Want to make sure I don't run late",
    "Sis, sending you so much love today. You've got this",
    "Dad, I'll be there at noon to help you with the shed. Bringing coffee",
    "Mom, tell Grandma I'll call her tomorrow afternoon",
    "Hi family, just landed!! Will see everyone at Mom's around 8",
    "Hey bro, congrats on the house!! So proud of you and Kate",
    "Mom, yes I'm wearing a coat. Yes I remembered my umbrella. Love you 😂",
    "Dad, any chance you can help me move the couch next weekend? Bribery in the form of lunch available",
    "Sis, I picked up the gift for Mom. It's perfect — she's going to love it",
    "Grandma, your cookies arrived and I've already eaten three. Thank you ❤️",
    "Mom, I'll handle the Thanksgiving pies this year. Just tell me how many people",
    "Hi Dad, I think the plumber is coming Tuesday. I'll be at the house to let him in",
    "Hey family! I posted some photos from last weekend. Check your email",
    "Mom, I love you so much. Just wanted to remind you",
    "Sis, your voicemail made me cry (in a good way). Calling you tonight",
    "Dad, you were right about the tires. Got them rotated this morning",
    "Aunt Linda, planning to stop by with flowers on Sunday. Does afternoon work?",
    "Hi Mom, I'm okay! Long week but nothing to worry about. Tell me about yours",
    "Grandma, I'm sending you pictures of the garden. You'd love how the tomatoes are coming in",
    "Hey bro, Mom told me about the promotion. HUGE. So proud of you",
    "Mom, can you send me the address of the hall for Sunday? I lost the text",
    "Love you all. Talk soon ❤️",
]

BASELINE_HISTORY_BY_RELATIONSHIP = {
    "professional": PROFESSIONAL_SENT_HISTORY,
    "friend": FRIEND_SENT_HISTORY,
    "family": FAMILY_SENT_HISTORY,
}


# =============================================================================
# DATASET - 3 TOTAL SCENARIOS (unchanged)
# =============================================================================

SCENARIOS = [
    {
        "id": 1,
        "relationship_type": "professional",
        "subject": "Rescheduling Product Demo for Regional Team",
        "action_item": "Propose a new time slot for the demo.",
        "messages": [
            {
                "from": "sarah.johnson@clientco.com",
                "to": ["maya.chen@yourcompany.com"],
                "cc": ["marketing@clientco.com"],
                "sent_by_alex": False,
                "body": (
                    "Thanks again for last week's discussion. We'd like to move forward with the product demo, "
                    "but the originally proposed slot no longer works for our regional team. Could you share 2 or 3 "
                    "alternate times for next Wednesday or Thursday?"
                ),
            },
            {
                "from": "maya.chen@yourcompany.com",
                "to": ["sarah.johnson@clientco.com"],
                "cc": ["marketing@clientco.com"],
                "sent_by_alex": True,
                "body": "Absolutely. I can send over some alternate options for next week.",
            },
            {
                "from": "sarah.johnson@clientco.com",
                "to": ["maya.chen@yourcompany.com"],
                "cc": ["marketing@clientco.com", "ops@clientco.com"],
                "sent_by_alex": False,
                "body": (
                    "Great, thank you. If possible, we'd prefer something after 2 PM CET so our New York team can also join."
                ),
            },
        ],
    },
    {
        "id": 2,
        "relationship_type": "friend",
        "subject": "Need Help Moving on Sunday",
        "action_item": "Reply whether you can help with the move.",
        "messages": [
            {
                "from": "jordan.lee@gmail.com",
                "to": ["maya.chen@gmail.com"],
                "cc": [],
                "sent_by_alex": False,
                "body": (
                    "Bro, any chance you can help me move this Sunday morning? "
                    "It's mostly boxes, not too much furniture. I can bribe you with coffee and pizza."
                ),
            },
            {
                "from": "maya.chen@gmail.com",
                "to": ["jordan.lee@gmail.com"],
                "cc": [],
                "sent_by_alex": True,
                "body": "Haha, the pizza offer is strong. What time were you planning to start?",
            },
            {
                "from": "jordan.lee@gmail.com",
                "to": ["maya.chen@gmail.com"],
                "cc": [],
                "sent_by_alex": False,
                "body": "Around 9 AM. Should only take a couple of hours if all goes well.",
            },
        ],
    },
    {
        "id": 3,
        "relationship_type": "family",
        "subject": "Grandma's Doctor Appointment",
        "action_item": "Reply whether you can help with transportation.",
        "messages": [
            {
                "from": "sister.chen@gmail.com",
                "to": ["maya.chen@gmail.com"],
                "cc": [],
                "sent_by_alex": False,
                "body": (
                    "Hey, Grandma has a doctor's appointment on Thursday morning. "
                    "I might get stuck at work. Can you take her if needed?"
                ),
            },
            {
                "from": "maya.chen@gmail.com",
                "to": ["sister.chen@gmail.com"],
                "cc": [],
                "sent_by_alex": True,
                "body": "I should be able to help. What time is the appointment?",
            },
            {
                "from": "sister.chen@gmail.com",
                "to": ["maya.chen@gmail.com"],
                "cc": [],
                "sent_by_alex": False,
                "body": (
                    "It's at 10 AM, but she'd need to leave by 9:15. "
                    "I can confirm tonight if my meeting gets moved."
                ),
            },
        ],
    },
]


# =============================================================================
# NEW QUALITY HELPERS
# =============================================================================

SIGNOFF_INSTRUCTIONS = {
    "professional": "End with a professional sign-off such as 'Best,\\nAlex' or 'Regards,\\nAlex'.",
    "friend": "End naturally with no formal sign-off. Optionally just 'Maya' if it feels natural, or nothing at all.",
    "family": "End warmly but simply. A bare 'Maya' or no explicit sign-off is fine.",
}


def select_few_shot_examples(relationship_type: str) -> List[str]:
    """Pick 4 hand-picked representative examples from baseline history."""
    history = BASELINE_HISTORY_BY_RELATIONSHIP[relationship_type]
    indices = {
        "professional": [0, 4, 14, 26],
        "friend": [1, 5, 23, 36],
        "family": [0, 14, 17, 33],
    }
    return [history[i] for i in indices.get(relationship_type, [0, 10, 25, 40])]


def baseline_to_behavioral_instructions(baseline: Dict[str, Any]) -> str:
    instructions: List[str] = []
    ext = float(baseline.get("int_extraversion", 0.5))
    agr = float(baseline.get("int_agreeableness", 0.5))
    con = float(baseline.get("int_conscientiousness", 0.5))
    opn = float(baseline.get("int_openness", 0.5))
    neu = float(baseline.get("int_neuroticism", 0.5))
    apr = float(baseline.get("int_appreciation", 0.5))

    if ext < 0.5:
        instructions.append("Keep responses measured and not overly enthusiastic.")
    elif ext > 0.7:
        instructions.append("Be energetic and expressive, but still sound like a real person.")

    if agr > 0.7:
        instructions.append("Be cooperative and willing to help, but don't be effusive or over-the-top about it.")
    elif agr < 0.4:
        instructions.append("Be direct and straightforward. Skip unnecessary pleasantries.")

    if con > 0.7:
        instructions.append("Confirm specifics, dates, times, and next steps clearly.")
    elif con < 0.4:
        instructions.append("Keep it loose — don't over-structure the reply.")

    if neu < 0.4:
        instructions.append("Stay calm and steady. Don't add unnecessary worry, urgency, or hedging.")
    elif neu > 0.6:
        instructions.append("It's okay to express mild concern or caution where appropriate.")

    if opn > 0.6:
        instructions.append("Be open to suggestions and flexible on logistics.")

    if apr > 0.6:
        instructions.append(
            "Show appreciation where natural, but keep it brief — a short 'thanks' not a paragraph of gratitude."
        )

    return "\n".join(f"- {inst}" for inst in instructions)


# =============================================================================
# HELPERS (kept)
# =============================================================================

def extract_json_object(text: str) -> Dict[str, Any]:
    if not text:
        raise ValueError("Empty model response text")

    cleaned = text.strip().replace("```json", "").replace("```", "").strip()

    if cleaned.startswith("{") and cleaned.endswith("}"):
        return json.loads(cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start:end + 1])

    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        raise ValueError("No JSON object found in model response")
    return json.loads(m.group(0))


def _model_allows_custom_temperature(model: str) -> bool:
    """GPT-5 family rejects non-default temperature (API returns 400)."""
    base = model.lower().split("/")[-1].strip()
    return not base.startswith("gpt-5")


def call_openai_json(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> Dict[str, Any]:
    for attempt in range(1, 6):
        try:
            kwargs: Dict[str, Any] = {
                "model": OPENAI_MODEL,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if _model_allows_custom_temperature(OPENAI_MODEL):
                kwargs["temperature"] = temperature

            resp = client.chat.completions.create(**kwargs)

            text = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            api_input_tokens = getattr(usage, "prompt_tokens", None) if usage else None
            api_output_tokens = getattr(usage, "completion_tokens", None) if usage else None
            tracker.log_call(
                call_type=(CURRENT_SCENARIO_META.get("call_type") or "unknown"),
                prompt_text=f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}",
                response_text=text,
                scenario_id=CURRENT_SCENARIO_META.get("scenario_id"),
                subject=CURRENT_SCENARIO_META.get("subject"),
                api_input_tokens=api_input_tokens,
                api_output_tokens=api_output_tokens,
            )
            return extract_json_object(text)

        except Exception as e:
            if attempt == 5:
                raise RuntimeError("OpenAI call failed after retries") from e
            wait = min(2 ** attempt, 20) + random.random()
            print(f"  [OpenAI error] {type(e).__name__}: {e}. Retrying in {wait:.1f}s")
            time.sleep(wait)

    raise RuntimeError("OpenAI call failed after retries")


def build_thread_text(scenario: Dict[str, Any]) -> str:
    lines: List[str] = []
    for i, m in enumerate(scenario["messages"], start=1):
        lines.append(f"Message {i}:")
        lines.append(f"From: {m.get('from', '')}")
        lines.append(f"To: {', '.join(m.get('to', []) or []) or '(none)'}")
        lines.append(f"Cc: {', '.join(m.get('cc', []) or []) or '(none)'}")
        lines.append(f"Sent by Maya: {m.get('sent_by_alex', False)}")
        lines.append("Body:")
        lines.append((m.get("body") or "").strip())
        lines.append("---")
    return "\n".join(lines)


def save_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json_if_exists(path: str, default: Any) -> Any:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


# =============================================================================
# STEP 1: BASELINE
# =============================================================================

def build_baseline_prompt(sent_messages: List[str], relationship_type: str) -> Tuple[str, str]:
    system_prompt = (
        "You are a TBP baseline extraction assistant. "
        "Return only valid JSON."
    )

    history_text = "\n".join(f"- {msg}" for msg in sent_messages)

    user_prompt = f"""
Generate a behavioral baseline for the email sender Maya Chen based on the historical sent messages below.

Relationship type: {relationship_type}

Return JSON with exactly these keys:
writing_style
int_extraversion
int_agreeableness
int_conscientiousness
int_openness
int_neuroticism
int_appreciation

Rules:
- writing_style: 1-2 sentence description
- all int_* values must be decimals from 0.00 to 1.00
- infer a realistic email communication profile
- reflect the relationship-specific communication style
- do not mention uncertainty
- do not include any extra keys

Historical sent messages:
{history_text}
""".strip()

    return system_prompt, user_prompt


def create_or_load_baseline(relationship_type: str) -> Dict[str, Any]:
    baseline_path = BASELINE_JSON_TEMPLATE.format(relationship_type=relationship_type)

    if os.path.exists(baseline_path):
        baseline = load_json_if_exists(baseline_path, {})
        if baseline:
            print(f"Loaded existing {relationship_type} baseline from {baseline_path}")
            return baseline

    sent_messages = BASELINE_HISTORY_BY_RELATIONSHIP[relationship_type]
    if len(sent_messages) != 50:
        raise ValueError(
            f"{relationship_type} baseline must contain exactly 50 emails, "
            f"but found {len(sent_messages)}"
        )

    print(f"Creating baseline for {relationship_type}...")
    system_prompt, user_prompt = build_baseline_prompt(sent_messages, relationship_type)

    CURRENT_SCENARIO_META["scenario_id"] = 0
    CURRENT_SCENARIO_META["subject"] = f"BASELINE_CREATION_{relationship_type.upper()}"
    CURRENT_SCENARIO_META["call_type"] = f"baseline_{relationship_type}"

    baseline = call_openai_json(system_prompt, user_prompt, temperature=0.2)

    required = [
        "writing_style",
        "int_extraversion",
        "int_agreeableness",
        "int_conscientiousness",
        "int_openness",
        "int_neuroticism",
        "int_appreciation",
    ]
    missing = [k for k in required if k not in baseline]
    if missing:
        raise ValueError(f"Baseline missing keys: {missing}")

    save_json(baseline_path, baseline)
    print(f"Saved {relationship_type} baseline to {baseline_path}")
    return baseline


# =============================================================================
# STEP 2: SUMMARY
# =============================================================================

def build_summary_prompts(scenario: Dict[str, Any]) -> Tuple[str, str]:
    system_prompt = (
        "You are a TBP thread summarization assistant. "
        "Return only valid JSON."
    )

    thread_text = build_thread_text(scenario)
    relationship_type = scenario["relationship_type"]
    expected_tag = RELATION_TO_TAG[relationship_type]

    user_prompt = f"""
Summarize the following email thread for Maya Chen.

Return JSON with exactly these keys:
subject
summary
next_action
contacts
criticality_outof10
is_action_for_user
tag
relationship_type

Rules:
- summary: 1-2 sentences
- next_action: 1 sentence
- contacts: object with keys "to" and "cc", each containing a list of emails
- criticality_outof10: integer from 1 to 10
- is_action_for_user: true or false
- tag must be exactly "{expected_tag}"
- relationship_type must be exactly "{relationship_type}"
- no extra keys

Thread:
{thread_text}
""".strip()

    return system_prompt, user_prompt


def summarize_thread(scenario: Dict[str, Any]) -> Dict[str, Any]:
    system_prompt, user_prompt = build_summary_prompts(scenario)

    CURRENT_SCENARIO_META["scenario_id"] = scenario["id"]
    CURRENT_SCENARIO_META["subject"] = scenario["subject"]
    CURRENT_SCENARIO_META["call_type"] = "summary"

    summary_obj = call_openai_json(system_prompt, user_prompt, temperature=0.2)

    required = [
        "subject",
        "summary",
        "next_action",
        "contacts",
        "criticality_outof10",
        "is_action_for_user",
        "tag",
        "relationship_type",
    ]
    missing = [k for k in required if k not in summary_obj]
    if missing:
        raise ValueError(f"Summary output missing keys: {missing}")

    if summary_obj["tag"] not in ALLOWED_TAGS:
        raise ValueError(f"Invalid tag: {summary_obj['tag']}")

    expected_rel = scenario["relationship_type"]
    if str(summary_obj["relationship_type"]).strip().lower() != expected_rel:
        raise ValueError(
            f"relationship_type mismatch in summary. Expected '{expected_rel}', got '{summary_obj['relationship_type']}'"
        )

    expected_tag = RELATION_TO_TAG[expected_rel]
    if summary_obj["tag"] != expected_tag:
        raise ValueError(f"Expected tag '{expected_tag}', got '{summary_obj['tag']}'")

    summary_obj["criticality_outof10"] = int(summary_obj["criticality_outof10"])
    if not (1 <= summary_obj["criticality_outof10"] <= 10):
        raise ValueError("criticality_outof10 must be between 1 and 10")

    if not isinstance(summary_obj["is_action_for_user"], bool):
        s = str(summary_obj["is_action_for_user"]).strip().lower()
        if s in ("true", "false"):
            summary_obj["is_action_for_user"] = (s == "true")
        else:
            raise ValueError("is_action_for_user must be boolean")

    return summary_obj


# =============================================================================
# STEP 3: REPLY
# =============================================================================

def build_reply_prompts(
    baseline: Dict[str, Any],
    summary_obj: Dict[str, Any],
    scenario: Dict[str, Any],
) -> Tuple[str, str]:
    system_prompt = (
        "You are a TBP reply generation assistant. "
        "Return only valid JSON."
    )

    relationship_type = scenario["relationship_type"]
    tone_info = RELATIONSHIP_TONE_GUIDE[relationship_type]
    thread_text = build_thread_text(scenario)

    behavioral_instructions = baseline_to_behavioral_instructions(baseline)
    examples = select_few_shot_examples(relationship_type)
    signoff_instruction = SIGNOFF_INSTRUCTIONS[relationship_type]

    user_prompt = f"""
Maya's baseline writing_style:
{baseline["writing_style"]}

Behavioral writing instructions (derived from Maya's baseline profile):
{behavioral_instructions}

Here are real examples of how Maya writes in {relationship_type} contexts:
- "{examples[0]}"
- "{examples[1]}"
- "{examples[2]}"
- "{examples[3]}"

Your reply MUST match this voice closely — same sentence length patterns, same level of formality, same way of expressing willingness to help.

Thread summary:
- subject: {summary_obj["subject"]}
- summary: {summary_obj["summary"]}
- next_action: {summary_obj["next_action"]}
- criticality_outof10: {summary_obj["criticality_outof10"]}
- is_action_for_user: {summary_obj["is_action_for_user"]}
- tag: {summary_obj["tag"]}
- relationship_type: {summary_obj["relationship_type"]}

Original email thread (for tone and context reference):
{thread_text}

Relationship tone guidance:
- relationship_type: {relationship_type}
- tone_style_used: {tone_info["style_name"]}
- instructions: {tone_info["writing_style"]}
- reply_length_hint: {tone_info["reply_length_hint"]}

Sign-off guidance:
{signoff_instruction}

Things Maya NEVER does in emails:
- Use placeholder text like [insert options] or [insert time]
- Use excessive exclamation marks (one per reply maximum)
- Say "Love you" or overly emotional closings in family emails
- Say "totally down", "Looking forward to it!", "sounds like a great deal" in friend emails
- Use filler phrases like "I understand your situation" or "I appreciate your flexibility"
- Write a reply longer than the hint specified above
- Start with "Hey [Name]!" with an exclamation mark
- Sound like a customer service bot or a corporate template

Return JSON with exactly these keys:
tone_style_used
reply_body
""".strip()

    return system_prompt, user_prompt


def generate_reply(
    baseline: Dict[str, Any],
    summary_obj: Dict[str, Any],
    scenario: Dict[str, Any],
) -> Dict[str, Any]:
    system_prompt, user_prompt = build_reply_prompts(baseline, summary_obj, scenario)

    CURRENT_SCENARIO_META["scenario_id"] = scenario["id"]
    CURRENT_SCENARIO_META["subject"] = scenario["subject"]
    CURRENT_SCENARIO_META["call_type"] = "reply"

    reply_obj = call_openai_json(system_prompt, user_prompt, temperature=0.5)

    required = ["tone_style_used", "reply_body"]
    missing = [k for k in required if k not in reply_obj]
    if missing:
        raise ValueError(f"Reply output missing keys: {missing}")

    if not str(reply_obj["reply_body"]).strip():
        raise ValueError("reply_body is empty")

    return reply_obj


# =============================================================================
# STEP 4: MODIFYREPLY (NEW)
# =============================================================================

def build_modify_reply_prompts(
    baseline: Dict[str, Any],
    summary_obj: Dict[str, Any],
    scenario: Dict[str, Any],
    draft_reply: str,
) -> Tuple[str, str]:
    system_prompt = "You are a TBP reply refinement assistant. Return only valid JSON."

    relationship_type = scenario["relationship_type"]
    tone_info = RELATIONSHIP_TONE_GUIDE[relationship_type]
    thread_text = build_thread_text(scenario)
    examples = select_few_shot_examples(relationship_type)
    signoff_instruction = SIGNOFF_INSTRUCTIONS[relationship_type]

    user_prompt = f"""
You are reviewing a draft email reply written as Maya Chen. Your job is to refine it so it sounds more authentically like Maya based on her real writing examples.

Maya's baseline writing_style:
{baseline["writing_style"]}

Here are real examples of how Maya writes in {relationship_type} contexts:
- "{examples[0]}"
- "{examples[1]}"
- "{examples[2]}"
- "{examples[3]}"

Thread summary:
- subject: {summary_obj["subject"]}
- summary: {summary_obj["summary"]}
- next_action: {summary_obj["next_action"]}
- is_action_for_user: {summary_obj["is_action_for_user"]}

Original email thread:
{thread_text}

Draft reply to review and refine:
"{draft_reply}"

Review checklist — fix any issues you find:
1. VOICE MATCH: Does it sound like the examples above? Same sentence length, same level of formality, same patterns? If not, rewrite to match.
2. ACTION ITEM: Does it address the expected action? ({scenario["action_item"]}) If not, add it.
3. LENGTH: Is it within the hint of {tone_info["reply_length_hint"]}? If too long, trim. If too short, it's fine.
4. NEGATIVE CONSTRAINTS: Does it violate any of these?
   - Placeholder text like [insert options]
   - Excessive exclamation marks (max one per reply)
   - "Love you" or overly emotional closings (family)
   - "totally down", "Looking forward to it!" (friend)
   - Filler phrases like "I understand your situation"
   - Sounds like a customer service bot
   If any violation found, fix it.
5. SIGN-OFF: {signoff_instruction}

Rules:
- If the draft is already good, return it with minimal or no changes
- Do NOT make the reply longer than the draft unless it was missing the action item
- Do NOT add new information that was not in the thread
- Do NOT change the overall intent of the reply
- Preserve Maya's natural voice above all else

Return JSON with exactly these keys:
modified_reply_body
modifications_made
tone_style_used

- modified_reply_body: the refined reply text
- modifications_made: a brief 1-2 sentence description of what you changed and why, or "No changes needed" if the draft was already good
- tone_style_used: the relationship tone style used
""".strip()

    return system_prompt, user_prompt


def modify_reply(
    baseline: Dict[str, Any],
    summary_obj: Dict[str, Any],
    scenario: Dict[str, Any],
    draft_reply: str,
) -> Dict[str, Any]:
    system_prompt, user_prompt = build_modify_reply_prompts(baseline, summary_obj, scenario, draft_reply)

    CURRENT_SCENARIO_META["scenario_id"] = scenario["id"]
    CURRENT_SCENARIO_META["subject"] = scenario["subject"]
    CURRENT_SCENARIO_META["call_type"] = "modify_reply"

    modify_obj = call_openai_json(system_prompt, user_prompt, temperature=0.3)

    required = ["modified_reply_body", "modifications_made", "tone_style_used"]
    missing = [k for k in required if k not in modify_obj]
    if missing:
        raise ValueError(f"ModifyReply output missing keys: {missing}")

    if not str(modify_obj["modified_reply_body"]).strip():
        raise ValueError("modified_reply_body is empty")

    return modify_obj


# =============================================================================
# CHECKPOINT + OUTPUT (kept)
# =============================================================================

def load_checkpoint() -> List[Dict[str, Any]]:
    return load_json_if_exists(CHECKPOINT_FILE, [])


def save_checkpoint(results: List[Dict[str, Any]]) -> None:
    save_json(CHECKPOINT_FILE, results)


def save_outputs(results: List[Dict[str, Any]]) -> None:
    save_json(OUTPUT_JSON, results)

    fieldnames = [
        "scenario_id",
        "dataset_group",
        "subject",
        "expected_action_item",
        "relationship_type",
        "tag",
        "summary",
        "next_action",
        "criticality_outof10",
        "is_action_for_user",
        "tone_style_used",
        "original_reply_body",
        "reply_body",
        "modifications_made",
    ]

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k) for k in fieldnames})

    print("\nSaved outputs:")
    print(f"  - {OUTPUT_JSON}")
    print(f"  - {OUTPUT_CSV}")
    print(f"  - {CHECKPOINT_FILE}")
    print(f"  - {BASELINE_JSON_TEMPLATE.format(relationship_type='professional')}")
    print(f"  - {BASELINE_JSON_TEMPLATE.format(relationship_type='friend')}")
    print(f"  - {BASELINE_JSON_TEMPLATE.format(relationship_type='family')}")


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_pipeline(scenarios: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baselines = {
        "professional": create_or_load_baseline("professional"),
        "friend": create_or_load_baseline("friend"),
        "family": create_or_load_baseline("family"),
    }

    results = load_checkpoint()
    done_ids = {r.get("scenario_id") for r in results if "scenario_id" in r}

    print("=" * 90)
    print("OPENAI TBP PIPELINE (V3, GPT-5 mini) - BASELINE -> SUMMARY -> REPLY -> MODIFYREPLY")
    print(f"Model: {OPENAI_MODEL}")
    print(f"Scenarios total: {len(scenarios)}")
    print(f"Completed from checkpoint: {len(done_ids)}")
    print("=" * 90)

    for idx, sc in enumerate(scenarios, start=1):
        sid = sc["id"]

        if sid in done_ids:
            print(f"[{idx}/{len(scenarios)}] Scenario {sid:02d} already done - skipping")
            continue

        relationship_type = sc["relationship_type"]
        baseline = baselines[relationship_type]

        print(f"\n[{idx}/{len(scenarios)}] Scenario {sid:02d} - {sc['subject']}")
        print(f"Relationship type: {relationship_type}")
        print(f"Expected action: {sc['action_item']}")

        summary_obj = summarize_thread(sc)
        reply_obj = generate_reply(baseline, summary_obj, sc)
        modify_obj = modify_reply(baseline, summary_obj, sc, reply_obj["reply_body"])

        record = {
            "scenario_id": sid,
            "dataset_group": sc["relationship_type"],
            "subject": summary_obj["subject"],
            "expected_action_item": sc["action_item"],
            "relationship_type": summary_obj["relationship_type"],
            "tag": summary_obj["tag"],
            "summary": summary_obj["summary"],
            "next_action": summary_obj["next_action"],
            "criticality_outof10": summary_obj["criticality_outof10"],
            "is_action_for_user": summary_obj["is_action_for_user"],
            "tone_style_used": modify_obj["tone_style_used"],
            "original_reply_body": reply_obj["reply_body"],
            "reply_body": modify_obj["modified_reply_body"],
            "modifications_made": modify_obj["modifications_made"],
        }

        results.append(record)
        save_checkpoint(results)

        original_preview = " ".join(reply_obj["reply_body"].split())[:120]
        modified_preview = " ".join(modify_obj["modified_reply_body"].split())[:120]
        print(f"  Original: {original_preview}...")
        print(f"  Modified: {modified_preview}...")
        print(f"  Changes:  {modify_obj['modifications_made']}")

        time.sleep(0.8)

    return results


if __name__ == "__main__":
    results = run_pipeline(SCENARIOS)
    save_outputs(results)
    tracker.save()
    tracker.print_summary()
    print("\nDone.")

