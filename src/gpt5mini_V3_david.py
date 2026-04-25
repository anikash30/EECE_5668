"""
OpenAI Pure TBP Pipeline V3 — David Reinhardt (GPT-5 mini)

RUN_PREFIX: gpt5mini_V3_david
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

RUN_PREFIX = "gpt5mini_V3_david"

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
    "Hello, I have reviewed the Q3 financials and attached my annotations. Please advise if further detail is required.",
    "Thank you for the update. I will incorporate the revised figures into the board memo and circulate by Thursday.",
    "Confirming receipt of the signed agreement. I will file the executed copy with legal records this afternoon.",
    "Per our discussion yesterday, I am proceeding with the vendor evaluation. A short list should be ready by Friday.",
    "I have scheduled the compliance review for Tuesday at 10:00 AM. Please confirm availability.",
    "Regarding the pricing model, I suggest we deprecate the tiered structure and move to a flat rate. Rationale attached.",
    "The deployment is on track. All checkpoints have been met. I will provide a final status report Monday.",
    "I cannot attend the 2 PM meeting due to a scheduling conflict. Please forward the minutes at your convenience.",
    "Please find the revised contract attached. Changes are tracked in red. A summary of edits is included on page one.",
    "I have completed the risk assessment. Three items require executive attention. I will flag them in the brief.",
    "Noted. I will follow up with the procurement team and report back.",
    "The audit preparation is underway. All required documentation has been collected and indexed.",
    "To clarify: the proposal is approved in principle, pending final sign-off from finance.",
    "I recommend deferring the announcement until Q4. The current messaging is inconsistent with the broader strategy.",
    "Thank you for the introduction. I will reach out to Ms. Kwan directly to coordinate next steps.",
    "The updated roadmap reflects the feedback from last week's review. Please circulate to stakeholders by EOD Wednesday.",
    "I have reviewed the redlines and agree with the proposed changes to sections two and four. Section three requires further discussion.",
    "Confirming the 9 AM slot for Thursday. I will prepare talking points in advance and share them the night before.",
    "The data integrity issue has been resolved. Root cause was a mismatched schema in the staging environment.",
    "I will be out of office from the 12th to the 16th. For urgent matters during that period, please contact Mr. Henderson.",
    "The results of the pilot are summarized in the attached document. Key finding: a 14 percent improvement in throughput.",
    "I acknowledge the request. However, I would like to flag that the proposed timeline carries meaningful execution risk.",
    "The board package is final. Hard copies will be distributed Monday morning, and digital copies this afternoon.",
    "I have no objections to the proposed reorganization. The revised reporting lines appear reasonable.",
    "Per your request, I have drafted the response to regulator inquiry. Please review at your convenience.",
    "The forecasting model has been updated with the latest macro assumptions. Results are available in the shared folder.",
    "I will join the call five minutes late due to an overlapping meeting. Please begin without me.",
    "Noted, and agreed. I will revise the policy language and resubmit for your review by Wednesday.",
    "The external auditor has requested three additional schedules. I have prepared two; the third will follow tomorrow.",
    "I recommend we pause the initiative pending further clarity from the legal team.",
    "To summarize today's decisions: we will proceed with Option B, revisit pricing in Q4, and schedule a follow-up in six weeks.",
    "Please find attached a structured summary of the stakeholder concerns. I have grouped them by priority.",
    "I defer to your judgment on the staffing question, though I would note that additional bandwidth may be required in engineering.",
    "The contract has been fully executed. Copies are on file with both parties as of this morning.",
    "I appreciate the thorough review. Comments have been addressed, and a revised draft is attached.",
    "Following up on my previous message regarding the budget reforecast. Please advise on timing at your earliest convenience.",
    "The quarterly metrics are consistent with expectations. No escalation is required at this time.",
    "I confirm the proposed agenda. I will add one additional item regarding the procurement policy update.",
    "The training materials have been finalized. They will be available on the internal portal by Friday.",
    "I respectfully disagree with the proposed allocation. A memo outlining my reasoning is forthcoming.",
    "The outstanding action items from the March meeting have been completed. A status note is attached for the record.",
    "Please accept my regrets for the scheduling delay. I will have the revised timeline to you by Tuesday.",
    "I have forwarded the inquiry to the appropriate department. You should receive a direct response within two business days.",
    "The security review is complete. No findings require remediation. A copy of the report is attached.",
    "Thank you for the clarification. Based on your guidance, I will proceed with the original plan.",
    "I note that the deadline has shifted. I will adjust the downstream milestones accordingly and share the revised schedule.",
    "The final invoice is enclosed. Payment terms are net 30, as per the existing agreement.",
    "I would prefer to address this matter in person rather than via email. I will stop by your office this afternoon.",
    "For the record: I approved the expense on April 14 and the reimbursement was processed on April 18.",
    "Confirming that all items on the close-out checklist have been completed. This engagement is formally closed.",
]

FRIEND_SENT_HISTORY = [
    "Saturday works. I will meet you at the restaurant at 7.",
    "Thanks for the book recommendation. I finished it over the weekend and enjoyed it.",
    "I will not be able to make it to dinner Thursday. Rain check next week.",
    "Good to hear from you. I have been well. Work has been steady.",
    "The hike was excellent. I recommend the north trail if you go.",
    "Happy birthday. I hope the day is a good one.",
    "I appreciate the invitation, but I already have plans that evening.",
    "Yes, I saw the score. It was a close game.",
    "Let me know when you have a weekend free. I would be glad to help you move.",
    "I am running about ten minutes behind. Apologies.",
    "I will bring the wine. Red or white, preference?",
    "Thank you for checking in. I am doing fine.",
    "The photos turned out well. I will send the full set this weekend.",
    "I was thinking about that conversation we had. You made a good point.",
    "Dinner was good. Thanks for picking the place.",
    "I can swing by Sunday afternoon if that works. Around 2.",
    "The recipe worked. The bread was slightly overproofed but edible.",
    "I will not be in town that weekend. Have fun without me.",
    "Congratulations on the new apartment. Happy to help with the move.",
    "Sorry to hear that. Let me know if there is anything I can do.",
    "I agree. That movie was better than expected.",
    "Yes, I remember. It has been a long time.",
    "I can cover dinner tonight. You can get the next one.",
    "Sounds reasonable. Count me in.",
    "I will look at my calendar and get back to you tomorrow.",
    "Good call. The new place is much better than the old one.",
    "Happy to listen if you want to talk. No pressure.",
    "I received the package. Thank you.",
    "The trip sounds great. I will plan to drive down Friday evening.",
    "I finished the project last night. Took longer than expected.",
    "I appreciate you thinking of me. I will be there.",
    "The weather forecast does not look good for Saturday. We may need to reschedule.",
    "Thanks for the heads up. I will plan accordingly.",
    "No, I have not seen that show. I will add it to the list.",
    "The meeting ran long. I will call you tomorrow if that works.",
    "Good to see you the other night. Let us do it again soon.",
    "I am sorry for your loss. Please let me know if I can help in any way.",
    "The coffee shop on Elm is better than the one on Maple. In my experience.",
    "Glad to hear the interview went well. I expected nothing less.",
    "I will be there at 6. Bringing the board game.",
    "You are right. I should probably get more sleep.",
    "The article was interesting. I am not sure I agree with the conclusion.",
    "Received. I will read it over the weekend.",
    "Three years now. Hard to believe.",
    "Thanks for covering for me last week. I owe you one.",
    "I am glad it worked out. You made the right call.",
    "Let me know when you are free. I will make time.",
    "The concert was good. Not my favorite venue, but the band was solid.",
    "Take care of yourself. Talk soon.",
    "Understood. I will plan for a later start time.",
]

FAMILY_SENT_HISTORY = [
    "Hi Mom. I arrived home safely. Thanks for dinner.",
    "Dad, the car is running well after the service. Thank you for recommending that mechanic.",
    "Hello Grandma. I hope you are feeling well this week.",
    "Mom, I will be home for the weekend of the 18th. Please let me know if that timing works.",
    "Happy anniversary, Mom and Dad. Thirty years is a real achievement.",
    "Hi Aunt Susan. Thank you for the birthday card. It was thoughtful of you.",
    "Mom, I received the photos. Grandma looks well.",
    "Dad, I will call you Sunday afternoon to discuss the property taxes.",
    "Hello family. Wishing everyone a good Thanksgiving. I regret that I cannot be there this year.",
    "Mom, the form has been submitted. You do not need to worry.",
    "Dad, I can help with the gutters next weekend. Saturday morning works best.",
    "Grandma, thank you for the letter. I have read it twice.",
    "Mom, I am doing well. No need for concern.",
    "Hi sis. Congratulations on the new job. It sounds like a good fit.",
    "Dad, yes, I did have the oil changed last month. Confirmed.",
    "Mom, I can bring a side dish Sunday. A salad, if that is acceptable.",
    "Uncle Ray, thank you for the check-in. Things are going well on my end.",
    "Sis, I can watch the dog that weekend. Drop him off Friday afternoon.",
    "Mom, the flowers are lovely. Thank you for sending them.",
    "Dad, I watched the game. Disappointing result, but it was a fair outcome.",
    "Happy birthday, big brother. Hope it was a good day.",
    "Hi Dad. I received the package. Thank you.",
    "Sis, the photos from your trip were impressive. The landscape looked remarkable.",
    "Mom, I appreciate the concern. I am taking care of myself.",
    "Hi cousin. Graduate school is manageable. How are things on your end?",
    "Dad, I have been eating well. I made dinner three nights this week.",
    "Aunt Mei, thank you for the advice last week. It was helpful.",
    "Mom, dinner on Saturday is at 6, correct? I want to arrive on time.",
    "Sis, sending you my best. You will handle this well.",
    "Dad, I will arrive at noon Saturday. I will bring tools.",
    "Mom, please tell Grandma I will call her tomorrow at 3 PM.",
    "Hi family. I have landed. I will see everyone at Mom's house by 8.",
    "Bro, congratulations on the house. Well earned.",
    "Mom, yes I remembered my coat. Also my umbrella. Thank you for asking.",
    "Dad, I can help move the couch next weekend. Saturday afternoon is best.",
    "Sis, the gift for Mom has been picked up. I left it on her porch.",
    "Grandma, the cookies arrived. Thank you. They are excellent as always.",
    "Mom, I will handle the pies this year. Please let me know the final headcount.",
    "Dad, the plumber is scheduled for Tuesday at 10. I will be at the house.",
    "Hi family. Photos from last weekend are in the shared album.",
    "Mom, I love you. Call me when you have a chance.",
    "Sis, I received your message. I will call this evening.",
    "Dad, you were correct about the tires. They are rotated.",
    "Aunt Susan, I plan to visit Sunday afternoon. Around 2 PM, if that works.",
    "Mom, I am doing fine. Work has been busy but manageable.",
    "Grandma, the garden is doing well. I will send photos this weekend.",
    "Bro, Mom told me about the promotion. Well deserved.",
    "Mom, can you forward me the address? I no longer have the original message.",
    "Hi everyone. Talk soon.",
    "Dad, the estimate came in lower than expected. Proceeding with the repair.",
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
                "to": ["david.reinhardt@yourcompany.com"],
                "cc": ["marketing@clientco.com"],
                "sent_by_alex": False,
                "body": (
                    "Thanks again for last week's discussion. We'd like to move forward with the product demo, "
                    "but the originally proposed slot no longer works for our regional team. Could you share 2 or 3 "
                    "alternate times for next Wednesday or Thursday?"
                ),
            },
            {
                "from": "david.reinhardt@yourcompany.com",
                "to": ["sarah.johnson@clientco.com"],
                "cc": ["marketing@clientco.com"],
                "sent_by_alex": True,
                "body": "Absolutely. I can send over some alternate options for next week.",
            },
            {
                "from": "sarah.johnson@clientco.com",
                "to": ["david.reinhardt@yourcompany.com"],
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
                "from": "michael.schroeder@gmail.com",
                "to": ["david.reinhardt@gmail.com"],
                "cc": [],
                "sent_by_alex": False,
                "body": (
                    "Bro, any chance you can help me move this Sunday morning? "
                    "It's mostly boxes, not too much furniture. I can bribe you with coffee and pizza."
                ),
            },
            {
                "from": "david.reinhardt@gmail.com",
                "to": ["michael.schroeder@gmail.com"],
                "cc": [],
                "sent_by_alex": True,
                "body": "Haha, the pizza offer is strong. What time were you planning to start?",
            },
            {
                "from": "michael.schroeder@gmail.com",
                "to": ["david.reinhardt@gmail.com"],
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
                "from": "sister.reinhardt@gmail.com",
                "to": ["david.reinhardt@gmail.com"],
                "cc": [],
                "sent_by_alex": False,
                "body": (
                    "Hey, Grandma has a doctor's appointment on Thursday morning. "
                    "I might get stuck at work. Can you take her if needed?"
                ),
            },
            {
                "from": "david.reinhardt@gmail.com",
                "to": ["sister.reinhardt@gmail.com"],
                "cc": [],
                "sent_by_alex": True,
                "body": "I should be able to help. What time is the appointment?",
            },
            {
                "from": "sister.reinhardt@gmail.com",
                "to": ["david.reinhardt@gmail.com"],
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
    "friend": "End naturally with no formal sign-off. Optionally just 'David' if it feels natural, or nothing at all.",
    "family": "End warmly but simply. A bare 'David' or no explicit sign-off is fine.",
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
        lines.append(f"Sent by David: {m.get('sent_by_alex', False)}")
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
Generate a behavioral baseline for the email sender David Reinhardt based on the historical sent messages below.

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
Summarize the following email thread for David Reinhardt.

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
David's baseline writing_style:
{baseline["writing_style"]}

Behavioral writing instructions (derived from David's baseline profile):
{behavioral_instructions}

Here are real examples of how David writes in {relationship_type} contexts:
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

Things David NEVER does in emails:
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
You are reviewing a draft email reply written as David Reinhardt. Your job is to refine it so it sounds more authentically like David based on his real writing examples.

David's baseline writing_style:
{baseline["writing_style"]}

Here are real examples of how David writes in {relationship_type} contexts:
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
- Preserve David's natural voice above all else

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

