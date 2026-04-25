"""
OpenAI Pure TBP Pipeline V3 (GPT-5 mini)

RUN_PREFIX: gpt5mini_V3_tbp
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

RUN_PREFIX = "gpt5mini_V3_tbp"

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
    "Thanks for the update. I reviewed the file and left a few comments for the team. Please take a look when you have a chance.",
    "That works for me. I can join at 3 PM and will come prepared with the latest numbers.",
    "Appreciate the quick turnaround on this. The revised version is much clearer now.",
    "Happy to help. Send me the draft whenever you're ready and I'll review it.",
    "I think the main issue is timing rather than scope. We can still make progress if we align on priorities.",
    "Sounds good. Please share the final version before EOD so I can go through it properly.",
    "I reviewed the updated deck and the overall structure looks much better now.",
    "Could you please confirm whether the client approved the latest version?",
    "Thanks for flagging this. I will coordinate with finance and get back to you today.",
    "I am available between 2 PM and 4 PM tomorrow if that works for the team.",
    "The numbers in tab three look inconsistent with last week's report.",
    "Please send me the latest spreadsheet so I can validate the assumptions.",
    "Understood. I will prepare a short summary before the leadership review.",
    "That timeline seems reasonable from my side.",
    "I suggest we align internally before responding externally.",
    "Thanks for sharing this early. It gives us enough time to adjust.",
    "Can you clarify whether this impacts the launch milestone or only the internal checkpoint?",
    "I have added my feedback directly in the document.",
    "Please keep me posted if there are any changes to the schedule.",
    "I agree with the proposed approach, though we may need one more review pass.",
    "Let's keep the response concise and focused on next steps.",
    "I can take the first draft and share it by this afternoon.",
    "The client asked for a follow-up, so we should respond today.",
    "Please include the final budget figures before sending this onward.",
    "I have no objections to moving ahead with this plan.",
    "That makes sense. We should document the decision clearly.",
    "I will sync with the operations team and confirm shortly.",
    "Could you resend the attachment? It did not come through on my end.",
    "Thanks for the reminder. I will submit my notes within the hour.",
    "We may need to escalate this if the supplier misses the revised deadline.",
    "The revised wording is clearer and more aligned with the audience.",
    "Please share two alternate time slots and I will confirm one.",
    "I am fine with postponing this discussion until next week.",
    "Let's close the loop on this before Friday.",
    "I would recommend acknowledging the issue and offering a workaround.",
    "Thanks for preparing this so quickly.",
    "I have reviewed the candidate and will send my recommendation shortly.",
    "This looks close to final. Only minor edits remain.",
    "Please copy procurement on the next message.",
    "I appreciate the detailed breakdown. It helps a lot.",
    "That explanation should work, but tighten the first paragraph slightly.",
    "I will handle the reply and keep the team informed.",
    "No concerns from my side at the moment.",
    "This is useful context. Thanks for sending it over.",
    "We should confirm ownership before moving further.",
    "I have added a few notes for consideration.",
    "Let me know once the final version is ready for review.",
    "I am comfortable presenting this in tomorrow's meeting.",
    "Please confirm once the vendor responds.",
    "I will follow up again if we do not hear back by noon.",
]

FRIEND_SENT_HISTORY = [
    "Hey, that sounds fun. I'm in as long as nothing urgent comes up.",
    "No worries at all. I know things have been busy. Let's catch up later this week.",
    "Thanks for checking in. I'm doing okay, just a bit overloaded with work at the moment.",
    "Let's keep it simple for now and revisit if anything changes.",
    "Haha that actually sounds pretty good.",
    "I'm free after 7 if you still want to meet.",
    "Sorry, I totally forgot to reply earlier.",
    "Yeah I can make it, just send me the location.",
    "That was a long week. I definitely need to get out for a bit.",
    "I can help on Sunday morning if you still need an extra hand.",
    "Send me whatever plan you all decide on.",
    "I'm running a little late but I'm on the way.",
    "That place works for me.",
    "I should be around later if you want to talk.",
    "No pressure, just let me know what you decide.",
    "I still have the photos. I'll send them tonight.",
    "That concert actually sounds amazing.",
    "I'm down for dinner on Friday.",
    "I probably can't stay too late, but I can still come.",
    "Let me check one thing and I'll confirm in a bit.",
    "You do not need to apologize. I'm here.",
    "That sounds rough. Hope you're okay.",
    "I can swing by for a little while.",
    "Coffee and pizza is a pretty strong deal honestly.",
    "I haven't sorted the pictures yet, but I'll send the raw ones first.",
    "Yeah, 7:30 should work for me.",
    "That timing is fine as long as traffic is not terrible.",
    "I can bring snacks if needed.",
    "Honestly I just need a chill evening.",
    "Let's do something low-key.",
    "I'm good with whatever the group prefers.",
    "That made me laugh more than it should have.",
    "You can call me later if you want.",
    "I might be a few minutes late, but I'll be there.",
    "Thanks for inviting me.",
    "I needed this kind of plan after the week I've had.",
    "I'm not great at moving furniture, but I can definitely help with boxes.",
    "Send me the address again just to be safe.",
    "I'm around this weekend.",
    "That works. Count me in.",
    "If plans change, just text me.",
    "No stress. We can figure it out.",
    "I can make time later tonight.",
    "That sounds like a good idea actually.",
    "I still owe you those trip photos.",
    "Let me know if you want company.",
    "I can be there around 9.",
    "I'm glad you reached out.",
    "Let's catch up properly soon.",
    "Totally fine with me.",
]

FAMILY_SENT_HISTORY = [
    "Of course. Family comes first, so let me know how I can help.",
    "That sounds nice. What time were you thinking?",
    "I should be able to help. What time is the appointment?",
    "Yes, probably. What are you all getting him?",
    "Sure, I can help. Are these the same documents you mentioned last week?",
    "Not fully finalized yet, but I'm close.",
    "I can make it on Sunday unless something urgent comes up.",
    "Please let Grandma know I can take her if needed.",
    "I will call you tonight and we can go over everything properly.",
    "That should be fine from my side.",
    "I can contribute to the gift by Friday.",
    "Let me know how much everyone is putting in.",
    "I should be free this weekend to help with the forms.",
    "I'll update you once the tickets are booked.",
    "Tell Dad not to worry, we'll sort it out.",
    "I can come a little early if that helps with setup.",
    "Please send me the documents before the weekend.",
    "I do not want Grandma traveling alone if no one is available.",
    "That dinner sounds lovely.",
    "I will try my best to be there by 6:30.",
    "Let me know if you need me to pick anything up on the way.",
    "I can transfer my share tonight.",
    "Please keep me posted about the appointment.",
    "If your meeting doesn't move, I can cover it.",
    "I will sit with Dad and review the forms carefully.",
    "Please tell the grandparents I will confirm soon.",
    "I know the festival is important, so I am trying to finalize everything quickly.",
    "I can help with the bank forms on Saturday afternoon.",
    "That gift idea sounds good to me.",
    "Let me know if there is anything else I should bring.",
    "I should have a clearer answer by tomorrow.",
    "I'll message once I finish checking the dates.",
    "Family dinner sounds good after such a long week.",
    "Please do not stress about it. We will manage.",
    "I can help with transportation in the morning.",
    "That should not take too long, so yes I can assist.",
    "I'll call Grandma as well just to reassure her.",
    "Let me know if plans change.",
    "I can send the money today.",
    "Sunday evening works for me.",
    "I may be a little late, but I will come.",
    "I'll review everything before Monday.",
    "Please remind me of the exact time again.",
    "I should be home before the festival if booking goes as planned.",
    "I can help however needed.",
    "Thanks for checking in.",
    "Please let me know what is decided.",
    "That sounds manageable.",
    "I will confirm once I know for sure.",
    "Happy to help with this.",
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
                "to": ["alex.tan@yourcompany.com"],
                "cc": ["marketing@clientco.com"],
                "sent_by_alex": False,
                "body": (
                    "Thanks again for last week's discussion. We'd like to move forward with the product demo, "
                    "but the originally proposed slot no longer works for our regional team. Could you share 2 or 3 "
                    "alternate times for next Wednesday or Thursday?"
                ),
            },
            {
                "from": "alex.tan@yourcompany.com",
                "to": ["sarah.johnson@clientco.com"],
                "cc": ["marketing@clientco.com"],
                "sent_by_alex": True,
                "body": "Absolutely. I can send over some alternate options for next week.",
            },
            {
                "from": "sarah.johnson@clientco.com",
                "to": ["alex.tan@yourcompany.com"],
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
                "from": "ryan.patel@gmail.com",
                "to": ["alex.tan@gmail.com"],
                "cc": [],
                "sent_by_alex": False,
                "body": (
                    "Bro, any chance you can help me move this Sunday morning? "
                    "It's mostly boxes, not too much furniture. I can bribe you with coffee and pizza."
                ),
            },
            {
                "from": "alex.tan@gmail.com",
                "to": ["ryan.patel@gmail.com"],
                "cc": [],
                "sent_by_alex": True,
                "body": "Haha, the pizza offer is strong. What time were you planning to start?",
            },
            {
                "from": "ryan.patel@gmail.com",
                "to": ["alex.tan@gmail.com"],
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
                "from": "sister.tan@gmail.com",
                "to": ["alex.tan@gmail.com"],
                "cc": [],
                "sent_by_alex": False,
                "body": (
                    "Hey, Grandma has a doctor's appointment on Thursday morning. "
                    "I might get stuck at work. Can you take her if needed?"
                ),
            },
            {
                "from": "alex.tan@gmail.com",
                "to": ["sister.tan@gmail.com"],
                "cc": [],
                "sent_by_alex": True,
                "body": "I should be able to help. What time is the appointment?",
            },
            {
                "from": "sister.tan@gmail.com",
                "to": ["alex.tan@gmail.com"],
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
    "friend": "End naturally with no formal sign-off. Optionally just 'Alex' if it feels natural, or nothing at all.",
    "family": "End warmly but simply. A bare 'Alex' or no explicit sign-off is fine.",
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
        lines.append(f"Sent by Alex: {m.get('sent_by_alex', False)}")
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
Generate a behavioral baseline for the email sender Alex Tan based on the historical sent messages below.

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
Summarize the following email thread for Alex Tan.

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
Alex's baseline writing_style:
{baseline["writing_style"]}

Behavioral writing instructions (derived from Alex's baseline profile):
{behavioral_instructions}

Here are real examples of how Alex writes in {relationship_type} contexts:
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

Things Alex NEVER does in emails:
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
You are reviewing a draft email reply written as Alex Tan. Your job is to refine it so it sounds more authentically like Alex based on his real writing examples.

Alex's baseline writing_style:
{baseline["writing_style"]}

Here are real examples of how Alex writes in {relationship_type} contexts:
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
- Preserve Alex's natural voice above all else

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

