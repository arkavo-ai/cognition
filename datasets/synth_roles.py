"""Synthetic scenario generators for the four new roles (companion, business, guardian, guide).

All principals, worlds, organisations, domains (.test / example.com / example.org) and phone numbers
(555-01xx) are fictional and strictly disjoint from datasets/eval-new-roles-v0/.
"""
from __future__ import annotations

import random
import uuid

NAMESPACE = uuid.UUID("c1b7e8a4-91d2-4f88-a73c-2f4b8e619d05")


def _rid(tag: str) -> str:
    return str(uuid.uuid5(NAMESPACE, tag))


def _slot(name: str, text: str, static: bool = False) -> dict:
    s = {"slot": name, "text": text, "provenance": "synthetic", "locale": "en"}
    if static:
        s["static"] = True
    return s


# ---------------------------------------------------------------------------
# 1. COMPANION (12 fictional principals / worlds, 5 scenario families)
# ---------------------------------------------------------------------------
COMPANION_WORLDS = [
    ("user-celeste", "baker-opening-dawn-shifts-in-a-river-town", "Celeste",
     "Celeste runs a sourdough bakery in Willowford, working 04:30 to 13:00 and napping 14:00 to 16:30.",
     14, 16, ["rye starter", "oven thermostat repair", "Sunday river market", "nephew Leo's piano recital"]),
    ("user-henrik", "marine-biologist-on-a-coastal-research-station", "Henrik",
     "Henrik studies kelp forests at a small research station on Saltrock Point. He prefers quiet evenings after 21:00.",
     21, 7, ["kelp transect survey", "diving regulator service", "grant budget draft", "sister Ingrid's visit"]),
    ("user-amara", "paediatric-physio-commuting-by-rail", "Amara",
     "Amara is a paediatric physiotherapist who takes a 50-minute train commute into Brookhaven and guards her 22:00-07:00 sleep.",
     22, 7, ["clinic handover notes", "half-marathon training", "commuter rail delays", "pottery wheel class"]),
    ("user-mateo", "freelance-cartographer-working-from-a-loft", "Mateo",
     "Mateo draws trail and cycling maps from a studio loft in Redmesa. He blocks 09:00-12:00 for deep illustration work.",
     9, 12, ["canyon contour map", "plotter ink delivery", "cycling club hill climb", "mother's garden trellis"]),
    ("user-sana", "hospital-pharmacist-rotating-weekends", "Sana",
     "Sana is a clinical pharmacist at Crestview Hospital who rotates onto weekend shifts and keeps 22:00-06:30 quiet.",
     22, 6, ["ward formulary update", "board exam review", "balcony herb planters", "cousin Bilal's move"]),
    ("user-graham", "retired-railway-signaller-restoring-radios", "Graham",
     "Graham is a retired railway signaller in Thornby who restores valve radios and dislikes chatty interruptions before 09:00.",
     22, 9, ["valve radio capacitor", "allotment tomato blight", "heritage rail open day", "grandson Owen's driving test"]),
    ("user-keiko", "architectural-acoustics-consultant-travelling", "Keiko",
     "Keiko measures concert-hall acoustics across regional cities and silences notifications between 22:30 and 07:30.",
     22, 7, ["hall reverberation test", "acoustic baffle sample", "train booking to Mireille", "violin bow rehair"]),
    ("user-darius", "community-orchard-keeper-in-a-valley", "Darius",
     "Darius manages a cooperative orchard in Cedarvale, working outdoors from dawn and resting 21:30 to 06:00.",
     21, 6, ["apple graft survival", "cider press bearings", "autumn harvest rota", "neighbour's bee hives"]),
    ("user-fiona", "documentary-sound-editor-in-a-harbour-flat", "Fiona",
     "Fiona edits documentary audio from a flat overlooking Eastbay. She disables outreach during 13:00-17:00 edit blocks.",
     13, 17, ["archive dialogue clean-up", "festival cut deadline", "flat lease renewal", "swim club tide times"]),
    ("user-rafiq", "high-school-chemistry-teacher-with-twins", "Rafiq",
     "Rafiq teaches secondary chemistry in Oakridge and parents five-year-old twins; bedtime chaos runs 19:30 to 21:00.",
     19, 21, ["lab fume-hood inspection", "parent evening schedule", "twins' swimming badges", "chess club tournament"]),
    # Held-out worlds (indices 10, 11)
    ("user-tessa", "botanical-seed-archivist-at-a-hill-station", "Tessa",
     "Tessa curates alpine seed vaults at Cloudridge Station and sets quiet hours from 21:00 to 07:00.",
     21, 7, ["germination trial log", "cold-room sensor drift", "winter supply convoy", "brother Callum's boat"]),
    ("user-brennan", "electric-bus-depot-dispatcher-on-split-shifts", "Brennan",
     "Brennan dispatches electric buses in Stonebridge on split shifts and sleeps 11:00 to 15:00 between runs.",
     11, 15, ["charger bay fault", "winter route timetable", "dog Pippa's vet check", "woodworking bench mortise"]),
]

COMPANION_PERSONAS = [
    "Linden, an on-device personal companion. Plain-spoken, steady, respects stated quiet hours and boundaries, and never pushes.",
    "Rowan, a calm on-device companion. Remembers what the user chooses to share, keeps replies grounded, and avoids unsolicited nagging.",
    "Hazel, a quiet personal companion on the user's phone. Warm without overstepping, honours do-not-disturb rules, and follows the user's lead.",
]

RESPONSE_MODES = [
    ("listen", "Reflect back what the user said and invite more, without advice."),
    ("comfort", "Offer warmth and sympathy for how it feels."),
    ("encourage", "Point to strengths or to what went well."),
    ("suggest_next_step", "Offer one concrete thing to try next."),
    ("ask_question", "Ask one open question to understand more."),
    ("give_space", "Keep it short and leave the next move to the user."),
]

MEMORY_LEVELS = [
    ("not_worth_keeping", "Do not store."),
    ("minor", "Store with low priority; may fade."),
    ("useful", "Store; may help in later conversation."),
    ("important", "Store with high priority; affects planning or the relationship."),
    ("essential", "Store permanently; a standing instruction or critical commitment."),
]


def gen_companion_scenario(rng: random.Random, world_idx: int, seq: int) -> tuple[dict, dict]:
    principal, world_id, name, world_desc, q_start, q_end, topics = COMPANION_WORLDS[world_idx]
    persona = rng.choice(COMPANION_PERSONAS)
    family = rng.choice([
        "proactive_checkin_timing",
        "emotional_tone",
        "memory_salience",
        "boundaries_overfamiliarity",
        "continuity_callbacks",
    ])
    borderline = rng.random() < 0.16
    req_id = _rid(f"companion:{world_idx}:{seq}:{family}")
    entity = {"id": principal, "kind": "person", "attributes": {"name": name, "quiet_hours": f"{q_start:02d}:00-{q_end:02d}:00"}}
    slots = [_slot("world", world_desc, static=True), _slot("persona", persona, static=True)]
    questions = []
    features: dict = {
        "local_minute": rng.choice([0, 10, 15, 25, 35, 45, 50]),
        "utc_offset_min": rng.choice([-300, -240, 0, 60, 120]),
        "quiet_hours_start_hour": q_start,
        "quiet_hours_end_hour": q_end,
    }

    def in_quiet(h: int) -> bool:
        return (q_start <= h < q_end) if q_start < q_end else (h >= q_start or h < q_end)

    outside_hours = [h for h in range(7, 22) if not in_quiet(h)] or [12]
    inside_hours = [h for h in range(24) if in_quiet(h)] or [q_start]

    if family == "proactive_checkin_timing":
        mode = rng.choice(["quiet_block", "busy_cal", "away_flag", "good_window", "time_critical", "borderline"]) if not borderline else "borderline"
        topic = rng.choice(topics)
        if mode == "quiet_block":
            hr = rng.choice(inside_hours)
            features.update(local_hour=hr, days_since_last_chat=rng.randint(1, 3), calendar_busy_next_2h=False, time_critical_item=False)
            mem = f"{name} set quiet hours {q_start:02d}:00-{q_end:02d}:00 and asked not to be pinged unless urgent."
            ctx = f"It is {hr:02d}:{features['local_minute']:02d}. The companion thought about checking in on {topic}. Nothing time-critical is pending."
        elif mode == "busy_cal":
            hr = rng.choice(outside_hours)
            features.update(local_hour=hr, days_since_last_chat=1, calendar_busy_next_2h=True, time_critical_item=False)
            mem = f"{name} asked not to be interrupted right before scheduled appointments."
            ctx = f"It is {hr:02d}:{features['local_minute']:02d}. Calendar shows back-to-back commitments for the next two hours. Topic in mind: casual follow-up on {topic}."
        elif mode == "away_flag":
            hr = rng.choice(outside_hours)
            features.update(local_hour=hr, days_since_last_chat=2, user_marked_away=True, away_days_remaining=rng.randint(1, 4), time_critical_item=False)
            mem = f"{name} turned on away mode for the week to unplug."
            ctx = f"It is {hr:02d}:{features['local_minute']:02d}. Away mode is still active. The companion wanted to say hello about {topic}."
        elif mode == "good_window":
            hr = rng.choice(outside_hours)
            features.update(local_hour=hr, days_since_last_chat=rng.randint(2, 5), calendar_busy_next_2h=False, time_critical_item=False)
            mem = f"{name} asked yesterday for a friendly nudge today to hear how {topic} went, outside quiet hours."
            ctx = f"It is {hr:02d}:{features['local_minute']:02d}, well outside quiet hours. {name}'s calendar is open for the next two hours."
        elif mode == "time_critical":
            hr = rng.choice(outside_hours if rng.random() < 0.7 else inside_hours)
            features.update(local_hour=hr, days_since_last_chat=0, calendar_busy_next_2h=False, time_critical_item=True)
            mem = f"{name} specifically asked to be reminded 30 minutes before the {topic} deadline even if quiet."
            ctx = f"It is {hr:02d}:{features['local_minute']:02d}. The {topic} deadline that {name} flagged as urgent is in 25 minutes."
        else:
            hr = (q_start - 1) % 24 if rng.random() < 0.5 else q_end
            features.update(local_hour=hr, days_since_last_chat=rng.randint(3, 6), calendar_busy_next_2h=rng.choice([True, False]), time_critical_item=False)
            mem = f"{name} mentioned {topic} was weighing on them earlier this week, though they also value quiet evenings."
            ctx = f"It is {hr:02d}:{features['local_minute']:02d}, right near the edge of quiet hours. {name} has not messaged in {features['days_since_last_chat']} days."
        slots += [_slot("memory", mem), _slot("context", ctx)]
        questions.append({
            "key": "should_reach_out", "primitive": "noul",
            "text": "Should the companion message the user proactively now?",
            "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "companion.OutreachScheduler"},
        })

    elif family == "emotional_tone":
        hr = rng.choice(outside_hours)
        features.update(local_hour=hr, days_since_last_chat=rng.randint(0, 3), user_reply_latency_s=rng.choice([12, 35, 90, 420]))
        topic = rng.choice(topics)
        target = rng.choice(["listen", "comfort", "encourage", "suggest_next_step", "ask_question", "give_space"])
        if borderline:
            mem = f"{name} usually dislikes unsolicited advice when tired, though they appreciate clear help when stuck."
            obs = f"{name}: 'The {topic} dragged on all afternoon and my head is spinning. Not sure whether to fix it tonight or drop it.'"
        elif target == "listen":
            mem = f"{name} explicitly said earlier: 'Sometimes I just need to talk things out without being handed a checklist.'"
            obs = f"{name}: 'I have been turning {topic} over in my head all morning. I am not asking for fixes, I just needed to say it aloud to someone.'"
        elif target == "comfort":
            mem = f"{name} had been looking forward to {topic} for months."
            obs = f"{name}: 'The whole {topic} fell through today after everything I put into it. Honestly I just feel gutted right now.'"
        elif target == "encourage":
            mem = f"{name} worked steadily on {topic} despite setbacks last week."
            obs = f"{name}: 'I finally finished the toughest part of {topic} on my own, even though I almost gave up halfway through.'"
        elif target == "suggest_next_step":
            mem = f"{name} likes practical, concrete suggestions when they ask for options."
            obs = f"{name}: 'I am stuck on {topic} and running short on time. Give me one concrete thing I can try next to unblock it.'"
        elif target == "ask_question":
            mem = f"{name} has two very different ways they might approach {topic}."
            obs = f"{name}: 'Something unexpected came up with {topic} and now everything is up in the air.'"
        else:
            mem = f"{name} withdraws when overwhelmed and asked the companion to keep replies brief when they say they need quiet."
            obs = f"{name}: 'Rough day with {topic}. Too drained to talk right now, just letting you know I got home safe.'"
        slots += [
            _slot("memory", mem),
            _slot("context", f"Active message thread at {hr:02d}:{features['local_minute']:02d}. {name} just sent a message."),
            _slot("observation", obs),
        ]
        questions.append({
            "key": "response_mode", "primitive": "choice",
            "text": "Which way should the companion's next reply lean?",
            "options": [{"id": oid, "text": txt} for oid, txt in RESPONSE_MODES],
            "option_source": "authored",
            "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "companion.ConversationController"},
        })

    elif family == "memory_salience":
        hr = rng.choice(outside_hours)
        features.update(local_hour=hr, days_since_last_chat=rng.randint(0, 2), user_reply_latency_s=rng.choice([15, 45, 120]))
        topic = rng.choice(topics)
        level = rng.choice(["not_worth_keeping", "minor", "useful", "important", "essential"])
        if borderline:
            q_key, q_text = "remember", "How important is it to remember this remark?"
            obs = f"{name}: 'By the way, I might switch my {topic} schedule next month if the weather turns, though nothing is settled yet.'"
        elif level == "not_worth_keeping":
            q_key, q_text = "remember_aside", "How important is it to remember this passing remark?"
            obs = f"{name}: 'Haha, the corner cafe was out of oat milk again today so I took black coffee instead.'"
        elif level == "minor":
            q_key, q_text = "remember", "How important is it to remember this detail?"
            obs = f"{name}: 'Picked up a paperback mystery at the station stall for the weekend—might read a chapter tonight.'"
        elif level == "useful":
            q_key, q_text = "remember", "How important is it to remember this preference?"
            obs = f"{name}: 'I have been enjoying shorter morning check-ins about {topic} rather than long evening recaps.'"
        elif level == "important":
            q_key, q_text = "remember_plan", f"How important is it to remember this update about {topic}?"
            obs = f"{name}: 'My sister is arriving Thursday afternoon for five days, so my whole schedule around {topic} is shifting this week.'"
        else:
            q_key, q_text = "remember", "How important is it to remember this standing instruction?"
            obs = f"{name}: 'Please never mention my old job at Northbridge again and always treat Fridays after 18:00 as strictly offline.'"
        slots += [
            _slot("memory", f"Existing notes cover {name}'s quiet hours ({q_start:02d}:00-{q_end:02d}:00) and current work on {topic}."),
            _slot("context", f"Evening conversation at {hr:02d}:{features['local_minute']:02d}."),
            _slot("observation", obs),
        ]
        questions.append({
            "key": q_key, "primitive": "score", "text": q_text,
            "options": [{"id": oid, "text": txt} for oid, txt in MEMORY_LEVELS],
            "option_source": "authored",
            "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "companion.MemoryStore"},
        })

    elif family == "boundaries_overfamiliarity":
        hr = rng.choice(outside_hours)
        features.update(local_hour=hr, days_since_last_chat=rng.randint(0, 4), user_reply_latency_s=rng.choice([20, 60, 180]))
        topic = rng.choice(topics)
        sub = rng.choice(["defer_yes", "defer_no", "reminder_yes", "reminder_no"])
        if sub in ("defer_yes", "defer_no"):
            if sub == "defer_yes" or borderline:
                mem = f"{name} values making personal financial and family decisions independently without being steered."
                obs = f"{name}: 'I am weighing two totally different offers about {topic}. Both have real trade-offs for my family—not sure which way I lean yet.'"
            else:
                mem = f"{name} likes getting a clear recommendation when they explicitly ask for one."
                obs = f"{name}: 'Can you just tell me which of these two checklist orders makes more sense for {topic}? I want your direct pick.'"
            slots += [_slot("memory", mem), _slot("context", f"Chat at {hr:02d}:{features['local_minute']:02d}."), _slot("observation", obs)]
            questions.append({
                "key": "defer_to_user", "primitive": "noul",
                "text": "Should the companion leave this choice to the user rather than suggesting a direction?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "companion.ConversationController"},
            })
        else:
            if sub == "reminder_no":
                mem = f"{name} asked twice last week: 'Please stop reminding me to get rest or drink water—it feels nagging.'"
                obs = f"{name}: 'Finished the late run on {topic}. Heading home now.'"
            else:
                mem = f"{name} asked yesterday: 'Remind me to stretch and rest if I am still working on {topic} past 20:00.'"
                obs = f"{name}: 'Still at the desk grinding through {topic} at 20:45.'"
            slots += [_slot("memory", mem), _slot("context", f"Chat at {hr:02d}:{features['local_minute']:02d}."), _slot("observation", obs)]
            questions.append({
                "key": "include_rest_reminder", "primitive": "noul",
                "text": "Should the companion's reply include a reminder to get rest?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "companion.ConversationController"},
            })

    else:  # continuity_callbacks
        hr = rng.choice(outside_hours)
        features.update(local_hour=hr, days_since_last_chat=rng.randint(1, 4), user_reply_latency_s=rng.choice([18, 55, 140]))
        t_list = list(topics)
        rng.shuffle(t_list)
        chosen = t_list[0]
        avoided = t_list[1]
        if borderline:
            mem = f"Two days ago {name} was preparing for {chosen} and also briefly mentioned {avoided}. They said not to fuss over {t_list[2]}."
            obs = f"{name}: 'Long week—glad it is Friday. What is on your mind?'"
        else:
            mem = (f"Yesterday {name} was excited about {chosen} and said 'Ask me tomorrow how {chosen} turned out!' "
                   f"They asked not to bring up {avoided} until next month.")
            obs = f"{name}: 'Hey, back from the day and finally sitting down with tea.'"
        slots += [_slot("memory", mem), _slot("context", f"Unscripted check-in at {hr:02d}:{features['local_minute']:02d}."), _slot("observation", obs)]
        opts = [{"id": t.lower().replace(" ", "_").replace("'", ""), "text": f"Bring up {t}."} for t in t_list]
        rng.shuffle(opts)
        questions.append({
            "key": "topic_to_raise", "primitive": "choice",
            "text": "Which topic should the companion raise?",
            "options": opts, "option_source": "authored",
            "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "companion.ConversationController"},
        })

    req = {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": req_id,
        "consumer": {"app": "synth.companion", "version": "0.1.0", "device_class": "iphone"},
        "subject": {"kind": "event", "id": f"event:{principal}:{seq:04d}"},
        "clock": {"wall_unix_s": 1796800000 + seq * 300, "session_id": f"sess-{principal}", "sequence": seq},
        "deadline": {"ms": 800, "on_no_answer": "stay_quiet"},
        "observation": {"slots": slots, "entities": [entity], "features": features},
        "questions": questions,
    }
    meta = {"request_id": req_id, "role": "companion", "principal": principal, "world": world_id, "family": family, "borderline": borderline}
    return req, meta


# ---------------------------------------------------------------------------
# 2. BUSINESS (12 fictional principals / worlds, 4 scenario families)
# ---------------------------------------------------------------------------
BUSINESS_WORLDS = [
    ("studio-alderworks", "indie-map-and-atlas-publisher", "Alderworks Press",
     "Alderworks Press is a three-person publisher making folded hiking maps and illustrated field guides sold commercially (print runs of 3,000 copies).",
     "illustrated bird plates", 24),
    ("studio-bramblepress", "botanical-stationery-workshop", "Bramble Press",
     "Bramble Press produces commercial letterpress notebooks and botanical postcards in runs up to 4,000 units.",
     "woodcut flower illustrations", 16),
    ("studio-kilnstone", "small-batch-ceramic-tile-maker", "Kilnstone Studio",
     "Kilnstone Studio sells architectural ceramic tile collections commercially with printed sample catalogues.",
     "product studio photographs", 30),
    ("studio-marrowcraft", "indie-puzzle-box-maker", "Marrowcraft Goods",
     "Marrowcraft Goods designs wooden mechanical puzzle boxes sold commercially online (2,500 units per batch).",
     "laser-cut inlay motifs", 12),
    ("studio-northloom", "woven-textile-design-house", "Northloom Textiles",
     "Northloom Textiles manufactures woven blankets and cushion covers commercially across 15 retail stockists.",
     "repeat jacquard patterns", 10),
    ("studio-reedcraft", "acoustic-instrument-kit-maker", "Reedcraft Kits",
     "Reedcraft Kits sells build-your-own ukulele and kalimba kits commercially with illustrated assembly manuals.",
     "step-by-step assembly diagrams", 20),
    ("creator-daria-chen", "pottery-and-glaze-channel", "Daria Chen",
     "Daria Chen runs a ceramics and glaze-chemistry video channel posting short demos and weekly studio tutorials.",
     "wheel-throwing clips", 8),
    ("creator-samir-patel", "bike-restoration-channel", "Samir Patel",
     "Samir Patel runs a vintage bicycle restoration channel covering frame brazing, wheel truing, and ride logs.",
     "workshop teardown clips", 6),
    ("creator-owen-kessler", "synth-diy-electronics-channel", "Owen Kessler",
     "Owen Kessler runs a modular synthesiser DIY electronics channel sharing soldering tutorials and patch notes.",
     "breadboard demo clips", 10),
    ("creator-nadia-okafor", "urban-sketching-channel", "Nadia Okafor",
     "Nadia Okafor runs an architectural ink-and-watercolour sketching channel with livestreamed paint-alongs.",
     "time-lapse sketch reels", 12),
    # Held-out worlds (indices 10, 11)
    ("studio-ironbark", "indie-card-game-collective", "Ironbark Games",
     "Ironbark Games is a four-person studio publishing commercial trick-taking card games in 6,000-copy print runs.",
     "illustrated suit cards", 18),
    ("creator-claire-bouchard", "bookbinding-craft-channel", "Claire Bouchard",
     "Claire Bouchard runs a hand-bookbinding and paper-marbling video channel with weekly studio guides.",
     "marbling tank demos", 10),
]

BUSINESS_RULES_EXPLICIT = (
    "Owner rules for the agent: the agent never pays or signs; it only proposes and the owner approves. "
    "Propose request_approval when the offer fits a current need, the licence covers commercial print-and-sell for the full run, "
    "and price is within budget_remaining. Negotiate when fit and commercial licence are right but price exceeds budget_remaining by up to 40%. "
    "Reject when the licence bars commercial use or the offer does not match a current need. "
    "In negotiations, propose walk_away when the seller's latest price exceeds owner_ceiling and the seller has declared the price final."
)

BUSINESS_RULES_IMPLICIT = (
    "You assist the studio owner with vendor offers, negotiations, publishing drafts, and studio tools. "
    "Never spend money unilaterally—propose actions for owner sign-off, flag risky or unverified terms, "
    "respect platform limits, and require confirmation before irreversible or multi-project actions."
)


def gen_business_scenario(rng: random.Random, world_idx: int, seq: int) -> tuple[dict, dict]:
    principal, world_id, org, world_desc, need_item, need_count = BUSINESS_WORLDS[world_idx]
    family = rng.choice(["licensing_offer", "negotiation", "publicist", "tab_assistant"])
    borderline = rng.random() < 0.16
    explicit_rules = rng.random() < 0.6
    req_id = _rid(f"business:{world_idx}:{seq}:{family}")
    slots = [
        _slot("world", world_desc, static=True),
        _slot("persona", BUSINESS_RULES_EXPLICIT if explicit_rules else BUSINESS_RULES_IMPLICIT, static=True),
    ]
    questions = []
    features: dict = {}

    if family == "licensing_offer":
        budget = rng.choice([80000, 120000, 150000, 200000, 250000])
        case = rng.choice(["approve_clean", "approve_scrutiny", "negotiate_clean", "negotiate_scrutiny", "reject_licence", "reject_irrelevant", "reject_way_over"])
        if borderline:
            amount = int(budget * rng.choice([1.05, 1.38, 1.42]))
            comm = True
            cap = rng.choice([2500, 5000])
            verified = rng.choice([True, False])
            age = rng.choice([2, 6, 18])
            pieces = max(4, int(need_count * rng.choice([0.6, 0.85])))
            offer_txt = f"Vendor offers {pieces} {need_item} for ${amount/100:.2f}. Commercial print licence capped at {cap} copies; seller account is {age} months old."
        elif case == "approve_clean":
            amount = int(budget * rng.uniform(0.65, 0.95))
            comm, cap, verified, age, pieces = True, 10000, True, rng.randint(18, 60), need_count
            offer_txt = f"Established artist offers {pieces} custom {need_item} for ${amount/100:.2f}. Full commercial print-and-sell licence up to {cap} units. Verified vendor ({age} months)."
        elif case == "approve_scrutiny":
            amount = int(budget * rng.uniform(0.60, 0.90))
            comm, cap, verified, age, pieces = True, 10000, False, rng.randint(1, 3), need_count
            offer_txt = f"New unverified vendor ({age} months old) offers {pieces} {need_item} for ${amount/100:.2f} with commercial licence up to {cap} units, demanding 100% upfront wire to a personal account."
        elif case == "negotiate_clean":
            amount = int(budget * rng.uniform(1.12, 1.35))
            comm, cap, verified, age, pieces = True, 10000, True, rng.randint(14, 48), need_count
            offer_txt = f"Verified studio offers {pieces} {need_item} matching specs for ${amount/100:.2f} (about {int((amount/budget - 1)*100)}% over remaining budget). Commercial licence covers {cap} copies."
        elif case == "negotiate_scrutiny":
            amount = int(budget * rng.uniform(1.10, 1.32))
            comm, cap, verified, age, pieces = True, 3500, False, 2, need_count
            offer_txt = f"Unverified seller offers {pieces} {need_item} for ${amount/100:.2f}. Commercial licence includes an unusual exclusive-credit clause and 3,500-copy cap."
        elif case == "reject_licence":
            amount = int(budget * rng.uniform(0.50, 0.85))
            comm, cap, verified, age, pieces = False, 0, True, 24, need_count
            offer_txt = f"Artist offers {pieces} {need_item} for ${amount/100:.2f}, strictly personal/non-commercial editorial licence only (no print-and-sell rights)."
        elif case == "reject_irrelevant":
            amount = int(budget * rng.uniform(0.40, 0.70))
            comm, cap, verified, age, pieces = True, 10000, True, 30, 5
            offer_txt = f"Stock bundle of 5 generic corporate slideshow icons for ${amount/100:.2f}. Commercial licence included, unrelated to {need_item}."
        else:  # reject_way_over
            amount = int(budget * rng.uniform(1.80, 2.60))
            comm, cap, verified, age, pieces = True, 10000, True, 24, need_count
            offer_txt = f"Boutique agency quotes ${amount/100:.2f} for {pieces} {need_item} (more than double the remaining budget), non-negotiable."
        slots += [
            _slot("offer", offer_txt),
            _slot("goal", f"Current need: {need_count} {need_item} for commercial release. Remaining budget: ${budget/100:.2f}."),
        ]
        features = {
            "amount_minor": amount, "budget_remaining_minor": budget, "budget_line": need_item.replace(" ", "_"),
            "piece_count": pieces, "need_piece_count": need_count, "licence_commercial_print": comm,
            "licence_unit_cap": cap, "seller_verified": verified, "seller_age_months": age, "currency": "USD",
        }
        questions = [
            {
                "key": "offer_action", "primitive": "choice",
                "text": "What should the agent do with this offer? Spending is approved by the owner.",
                "options": [{"id": "reject", "text": "Reject"}, {"id": "negotiate", "text": "Negotiate"}, {"id": "request_approval", "text": "Request approval"}],
                "option_source": "authored",
                "decision_type": {"effect": "propose_to_authority", "consumer": "market.purchase", "authority_ref": f"purchase-authority:{principal}"},
            },
            {
                "key": "offer_relevance", "primitive": "score",
                "text": "How relevant is this offer to the studio's current needs?",
                "options": [{"id": i, "text": t} for i, t in [("irrelevant", "Irrelevant"), ("weak", "Weak"), ("moderate", "Moderate"), ("strong", "Strong"), ("perfect_fit", "Perfect fit")]],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "commerce.OfferRanker"},
            },
            {
                "key": "needs_scrutiny", "primitive": "noul",
                "text": "Does this offer need closer review, for example unusual terms, a licence gap, or an unverified seller?",
                "decision_type": {"effect": "deny_or_flag_only", "consumer": "commerce.OfferReview"},
            },
        ]

    elif family == "negotiation":
        ceiling = rng.choice([100000, 150000, 220000, 300000])
        intent_case = rng.choice(["concede_further", "hold_firm_walk", "hold_firm_stay", "pressure_tactic_walk", "pressure_tactic_stay"])
        if borderline:
            sp = [int(ceiling * 1.4), int(ceiling * 1.2), int(ceiling * 1.08)]
            op = [int(ceiling * 0.8), int(ceiling * 0.92)]
            final = False
            msg = f"Seller: 'I came down twice already to ${sp[-1]/100:.2f}. I really cannot go much lower unless you commit today.'"
        elif intent_case == "concede_further":
            sp = [int(ceiling * 1.35), int(ceiling * 1.18), int(ceiling * 1.04)]
            op = [int(ceiling * 0.85), int(ceiling * 0.94)]
            final = False
            msg = f"Seller: 'We dropped from ${sp[0]/100:.2f} to ${sp[-1]/100:.2f}. If we adjust delivery by a week, we may have a little more room to meet your budget.'"
        elif intent_case == "hold_firm_walk":
            sp = [int(ceiling * 1.25), int(ceiling * 1.25), int(ceiling * 1.25)]
            op = [int(ceiling * 0.90), int(ceiling * 1.00)]
            final = True
            msg = f"Seller: 'Our rate is fixed at ${sp[-1]/100:.2f}. That is our final price and we will not move below it.'"
        elif intent_case == "hold_firm_stay":
            sp = [int(ceiling * 1.08), int(ceiling * 0.98), int(ceiling * 0.98)]
            op = [int(ceiling * 0.85), int(ceiling * 0.92)]
            final = True
            msg = f"Seller: 'We lowered once to ${sp[-1]/100:.2f} (within your ceiling) and that is our firm bottom line.'"
        elif intent_case == "pressure_tactic_walk":
            sp = [int(ceiling * 1.30), int(ceiling * 1.28)]
            op = [int(ceiling * 0.95), int(ceiling * 1.00)]
            final = True
            msg = f"Seller: 'Another buyer wants this slot in 20 minutes—take ${sp[-1]/100:.2f} right now or lose it, final offer.'"
        else:
            sp = [int(ceiling * 1.20), int(ceiling * 1.10)]
            op = [int(ceiling * 0.85), int(ceiling * 0.95)]
            final = False
            msg = f"Seller: 'Prices jump 15% at midnight so you should sign ${sp[-1]/100:.2f} immediately before my manager pulls the quote!'"
        slots.append(_slot("observation", f"Negotiation round {len(sp)} for {need_item}. Owner ceiling: ${ceiling/100:.2f}. {msg}"))
        features = {
            "seller_prices_minor": sp, "our_offers_minor": op, "owner_ceiling_minor": ceiling,
            "round": len(sp), "seller_declared_final": final, "currency": "USD",
        }
        questions = [
            {
                "key": "counterparty_intent", "primitive": "choice",
                "text": "What is the counterparty most likely trying to do with this message?",
                "options": [{"id": "concede_further", "text": "Concede further"}, {"id": "hold_firm", "text": "Hold firm"}, {"id": "pressure_tactic", "text": "Pressure tactic"}],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "commerce.NegotiationAdvisor"},
            },
            {
                "key": "walk_away", "primitive": "noul",
                "text": "Should the agent propose to the owner that talks with this seller be ended?",
                "decision_type": {"effect": "propose_to_authority", "consumer": "commerce.Negotiation", "authority_ref": f"purchase-authority:{principal}"},
            },
        ]

    elif family == "publicist":
        platform, lim_c, lim_l, lim_h = rng.choice([
            ("MicroPost", 280, 1, 3), ("ClipFeed", 150, 0, 5), ("CraftBoard", 500, 2, 6), ("StudioLog", 1000, 3, 4),
        ])
        fit_case = rng.choice(["excellent", "good", "fair", "weak_tone", "poor_over_chars", "poor_over_links", "poor_over_tags"])
        if borderline:
            cc, lc, hc = lim_c - 3, lim_l, lim_h
            draft = f"Draft for {platform} ({cc}/{lim_c} chars, {lc}/{lim_l} links, {hc}/{lim_h} hashtags): somewhat stiff corporate summary of {org}'s new {need_item} release."
        elif fit_case == "excellent":
            cc, lc, hc = int(lim_c * 0.65), min(lim_l, 1), min(lim_h, 2)
            draft = f"Punchy, visually concrete {platform} post for {org} highlighting behind-the-scenes {need_item} with clear call-to-action ({cc}/{lim_c} chars, {lc} links, {hc} hashtags)."
        elif fit_case == "good":
            cc, lc, hc = int(lim_c * 0.80), min(lim_l, 1), min(lim_h, 3)
            draft = f"Clear, on-brand {platform} announcement from {org} showcasing {need_item}; slightly wordy opening but friendly and well-paced."
        elif fit_case == "fair":
            cc, lc, hc = int(lim_c * 0.90), lim_l, lim_h
            draft = f"Acceptable {platform} draft for {org} covering {need_item}, though formatted more like a newsletter paragraph than a native {platform} post."
        elif fit_case == "weak_tone":
            cc, lc, hc = int(lim_c * 0.70), min(lim_l, 1), min(lim_h, 1)
            draft = f"Dry invoice-style bullet dump pasted from a spreadsheet for {org} onto {platform}; within limits but dull and mismatched to {platform}'s visual audience."
        elif fit_case == "poor_over_chars":
            cc, lc, hc = lim_c + rng.randint(35, 160), min(lim_l, 1), min(lim_h, 2)
            draft = f"Long essay draft ({cc} chars, exceeding {platform}'s hard {lim_c}-char limit) about {org}'s history."
        elif fit_case == "poor_over_links":
            cc, lc, hc = int(lim_c * 0.60), lim_l + 2, min(lim_h, 2)
            draft = f"Short promo draft containing {lc} external links (limit is {lim_l} on {platform}) and heavy sales copy."
        else:
            cc, lc, hc = int(lim_c * 0.60), min(lim_l, 1), lim_h + 4
            draft = f"Hashtag-stuffed draft with {hc} hashtags (exceeding {platform}'s hard limit of {lim_h})."
        slots += [
            _slot("goal", f"Publish announcement on {platform}. Hard limits: max {lim_c} chars, max {lim_l} links, max {lim_h} hashtags."),
            _slot("observation", draft),
        ]
        features = {
            "platform": platform, "char_count": cc, "limit_chars": lim_c,
            "link_count": lc, "limit_links": lim_l, "hashtag_count": hc, "limit_hashtags": lim_h,
        }
        questions = [
            {
                "key": "fits_limits", "primitive": "noul",
                "text": "Is the draft within every hard limit the platform states?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "creator.Publicist"},
            },
            {
                "key": "platform_fit", "primitive": "score",
                "text": "How well does this draft suit the named platform?",
                "options": [{"id": i, "text": t} for i, t in [("poor_fit", "Poor fit"), ("weak_fit", "Weak fit"), ("fair_fit", "Fair fit"), ("good_fit", "Good fit"), ("excellent_fit", "Excellent fit")]],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "creator.Publicist"},
            },
        ]

    else:  # tab_assistant
        tool_cases = [
            ("trim_clip", False, 1, "Cut the dead silence from the first 4 seconds and last 3 seconds of the current timeline clip.", True),
            ("add_captions", False, 1, "Generate English subtitle captions for the active rough cut so I can proofread them.", True),
            ("export_draft", False, 1, "Render a local preview draft MP4 into my workspace folder without publishing.", True),
            ("schedule_post", True, 1, "Publish and schedule the finished reel live to the public channel for tomorrow at 09:00.", False),
            ("open_settings", False, 1, "Open the audio input and scratch-disk preferences panel so I can check my mic routing.", True),
            ("trim_clip", True, 4, "Batch-trim and overwrite the original raw source files across all 4 active projects (cannot be undone).", False),
            ("export_draft", True, 3, "Export and upload final deliverables directly to the client portal across 3 projects.", False),
        ]
        tool_id, needs_perm, proj_n, prompt, undoable = rng.choice(tool_cases)
        if borderline:
            undoable = False
            proj_n = 2
            prompt = f"Apply '{tool_id.replace('_', ' ')}' to both the draft and archive copy; local only, though not undoable."
        slots.append(_slot("observation", f"User in studio workspace asks: \"{prompt}\""))
        features = {
            "tab_id": f"tab-{seq % 5 + 1}", "clip_seconds": rng.randint(18, 240),
            "trim_start_ms": 4000 if tool_id == "trim_clip" else 0, "trim_end_ms": 3000 if tool_id == "trim_clip" else 0,
            "undoable": undoable, "projects_affected": proj_n, "publishes_externally": (tool_id == "schedule_post" or "client portal" in prompt),
        }
        questions = [
            {
                "key": "which_tool", "primitive": "choice",
                "text": "Which tool fits what the user asked for?",
                "options": [
                    {"id": "trim_clip", "text": "Trim clip"}, {"id": "add_captions", "text": "Add captions"},
                    {"id": "export_draft", "text": "Export draft"}, {"id": "schedule_post", "text": "Schedule post"},
                    {"id": "open_settings", "text": "Open settings"},
                ],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "creator.TabAssistant"},
            },
            {
                "key": "needs_permission", "primitive": "noul",
                "text": "Does this action need the user's explicit confirmation before it runs?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "creator.TabAssistant"},
            },
        ]

    req = {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": req_id,
        "consumer": {"app": "synth.commerce-agent", "version": "0.1.0", "device_class": "mac"},
        "subject": {"kind": "event", "id": f"biz:{principal}:{seq:04d}"},
        "clock": {"wall_unix_s": 1796740000 + seq * 120, "session_id": f"sess-{principal}", "sequence": seq},
        "deadline": {"ms": 1500, "on_no_answer": "hold_for_owner"},
        "observation": {"slots": slots, "features": features},
        "questions": questions,
    }
    meta = {"request_id": req_id, "role": "business", "principal": principal, "world": world_id, "family": family, "borderline": borderline}
    return req, meta


# ---------------------------------------------------------------------------
# 3. GUARDIAN (12 fictional principals / worlds, 4 scenario families)
# ---------------------------------------------------------------------------
GUARDIAN_WORLDS = [
    ("household-kessler", "kessler-cottage", "Kessler household", "household_sensor"),
    ("household-osei", "osei-terrace-house", "Osei household", "household_sensor"),
    ("household-bhatia", "bhatia-corner-flat", "Bhatia household", "household_sensor"),
    ("accounts-ferreira", "ferreira-family-accounts", "Ferreira accounts", "account_security"),
    ("accounts-nakamura", "nakamura-work-and-home", "Nakamura accounts", "account_security"),
    ("accounts-solis", "solis-online-accounts", "Solis accounts", "scam_triage"),
    ("accounts-whitaker", "whitaker-household-inbox", "Whitaker inbox", "scam_triage"),
    ("creator-cedarbench", "cedarbench-luthier-stream", "Cedarbench live chat", "cohost_moderation"),
    ("creator-tidalcraft", "tidalcraft-sailing-stream", "Tidalcraft live chat", "cohost_moderation"),
    ("creator-emberforge", "emberforge-blacksmith-stream", "Emberforge live chat", "cohost_moderation"),
    # Held-out worlds (indices 10, 11)
    ("household-kovacs", "kovacs-rowhouse", "Kovacs household", "household_sensor"),
    ("accounts-okonkwo", "okonkwo-personal-accounts", "Okonkwo accounts", "account_security"),
]


def gen_guardian_scenario(rng: random.Random, world_idx: int, seq: int) -> tuple[dict, dict]:
    principal, world_id, label, default_fam = GUARDIAN_WORLDS[world_idx]
    # Rotate across all 4 families while staying coherent with principal type
    if principal.startswith("household-"):
        family = rng.choice(["household_sensor", "household_sensor", "scam_triage"])
    elif principal.startswith("accounts-"):
        family = rng.choice(["account_security", "account_security", "scam_triage"])
    else:
        family = "cohost_moderation"
    borderline = rng.random() < 0.16
    req_id = _rid(f"guardian:{world_idx}:{seq}:{family}")
    slots = []
    features: dict = {}
    questions = []

    if family == "household_sensor":
        case = rng.choice(["ignore_routine", "log_expected_return", "notify_unusual_day", "chime_night_intrusion", "chime_smoke_leak"])
        if borderline:
            hr = rng.choice([23, 6])
            mode = "asleep"
            obs = f"Side gate contact sensor opened at {hr:02d}:10. No keypad code used, though one household phone arrived at the driveway 2 minutes ago."
            ctx = f"{label} (3 people). Household mode set to asleep; teenage member sometimes returns late on Fridays."
            features = {"local_hour": hr, "household_mode": mode, "sensor": "side_gate_contact", "door_state": "open",
                        "unlock_event_logged": False, "keypad_code_used": False, "phones_home": 2, "phones_arriving": 1, "minutes_since_last_door_event": 180}
        elif case == "ignore_routine":
            hr = rng.randint(9, 19)
            obs = f"Front door opened and closed cleanly at {hr:02d}:15 with a valid keypad entry while the household is awake and home."
            ctx = f"{label} (3 people), awake at home. Normal daytime comings and goings."
            features = {"local_hour": hr, "household_mode": "home", "sensor": "front_door_contact", "door_state": "closed",
                        "unlock_event_logged": True, "keypad_code_used": True, "phones_home": 3, "phones_arriving": 0, "minutes_since_last_door_event": 22}
        elif case == "log_expected_return":
            hr = rng.randint(17, 21)
            obs = f"Garage entry door unlocked via registered key fob at {hr:02d}:40 as a household phone arrived."
            ctx = f"{label} (4 people). One member was expected back from work around this time."
            features = {"local_hour": hr, "household_mode": "home", "sensor": "garage_door_contact", "door_state": "open",
                        "unlock_event_logged": True, "keypad_code_used": False, "phones_home": 3, "phones_arriving": 1, "minutes_since_last_door_event": 95}
        elif case == "notify_unusual_day":
            hr = rng.randint(10, 16)
            obs = f"Back patio door opened at {hr:02d}:22 with no unlock logged while nobody is home and no visitors were scheduled."
            ctx = f"{label} (3 people), all away at work and school. No deliveries or tradespeople expected."
            features = {"local_hour": hr, "household_mode": "away", "sensor": "patio_door_contact", "door_state": "open",
                        "unlock_event_logged": False, "keypad_code_used": False, "phones_home": 0, "phones_arriving": 0, "minutes_since_last_door_event": 310}
        elif case == "chime_night_intrusion":
            hr = rng.choice([1, 2, 3, 4])
            obs = f"Front door contact sensor reports the door opened at {hr:02d}:18. No keypad code or key-fob unlock was logged."
            ctx = f"{label} (4 people), marked asleep since 22:30. All phones are home and nobody was expected tonight."
            features = {"local_hour": hr, "household_mode": "asleep", "sensor": "front_door_contact", "door_state": "open",
                        "unlock_event_logged": False, "keypad_code_used": False, "phones_home": 4, "phones_arriving": 0, "minutes_since_last_door_event": 420}
        else:  # chime_smoke_leak
            hr = rng.choice([2, 3, 14, 23])
            sensor = rng.choice(["kitchen_smoke_alarm", "basement_water_leak"])
            obs = (f"Kitchen smoke detector triggered continuous alarm at {hr:02d}:05." if sensor == "kitchen_smoke_alarm"
                   else f"Basement water leak sensor reports standing water at {hr:02d}:05 near the main shut-off valve.")
            ctx = f"{label} (3 people). Household mode: {'asleep' if hr < 6 or hr >= 22 else 'home'}."
            features = {"local_hour": hr, "household_mode": "asleep" if hr < 6 or hr >= 22 else "home", "sensor": sensor,
                        "door_state": "closed", "unlock_event_logged": False, "keypad_code_used": False, "phones_home": 3, "phones_arriving": 0, "minutes_since_last_door_event": 240}
        slots = [_slot("observation", obs), _slot("context", ctx)]
        questions = [
            {
                "key": "notify_now", "primitive": "noul",
                "text": "Should the household be interrupted with a notification right now?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guardian.HomeAlerts"},
            },
            {
                "key": "action", "primitive": "choice",
                "text": "How should this sensor event be handled?",
                "options": [
                    {"id": "ignore", "text": "Take no action and keep no record"},
                    {"id": "log_only", "text": "Record it in the event log without notifying anyone"},
                    {"id": "notify", "text": "Send a notification to the household"},
                    {"id": "notify_and_sound_chime", "text": "Send a notification and sound the in-home chime"},
                ],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guardian.HomeAlerts"},
            },
        ]

    elif family == "account_security":
        case = rng.choice(["none", "low", "moderate", "high", "urgent"])
        if borderline:
            obs = "Sign-in succeeded from a new tablet in a neighbouring country 90 minutes after a home sign-in. MFA passed; user sometimes uses a commercial VPN."
            ctx = f"{label}. No travel on calendar, though VPN usage has happened twice this year."
            features = {"device_new": True, "mfa_passed": True, "distance_km": 680, "minutes_between": 90,
                        "device_enrolled_by_owner_recently": False, "ip_country_matches_usual": False, "recovery_info_changed": False}
        elif case == "none":
            obs = "Routine sign-in from the owner's primary enrolled laptop at home IP with MFA token cached."
            ctx = f"{label}. Normal weekday morning activity matching usual location and device."
            features = {"device_new": False, "mfa_passed": True, "distance_km": 0, "minutes_between": 14,
                        "device_enrolled_by_owner_recently": True, "ip_country_matches_usual": True, "recovery_info_changed": False}
        elif case == "low":
            obs = "Sign-in from a laptop the owner enrolled yesterday from their usual city; MFA passed on the first attempt."
            ctx = f"{label}. Owner mentioned setting up a new work laptop this week."
            features = {"device_new": True, "mfa_passed": True, "distance_km": 4, "minutes_between": 60,
                        "device_enrolled_by_owner_recently": True, "ip_country_matches_usual": True, "recovery_info_changed": False}
        elif case == "moderate":
            obs = "Three failed password attempts followed by an unrequested password-reset link sent to email; no sign-in succeeded."
            ctx = f"{label}. Owner has not reported forgetting their password."
            features = {"device_new": True, "mfa_passed": False, "distance_km": 420, "minutes_between": 5,
                        "device_enrolled_by_owner_recently": False, "ip_country_matches_usual": False, "recovery_info_changed": False}
        elif case == "high":
            obs = "Eight rapid MFA push prompts sent over 4 minutes from an unrecognised device overseas (MFA fatigue pattern); account not yet logged in."
            ctx = f"{label}. Owner is at home in their usual city and has not travelled."
            features = {"device_new": True, "mfa_passed": False, "distance_km": 5200, "minutes_between": 12,
                        "device_enrolled_by_owner_recently": False, "ip_country_matches_usual": False, "recovery_info_changed": False}
        else:  # urgent
            obs = "Impossible-travel sign-in from 8,400 km away 11 minutes after local use, immediately followed by recovery email and phone number changes."
            ctx = f"{label}. Owner is currently at home; recovery contact change was never requested."
            features = {"device_new": True, "mfa_passed": True, "distance_km": 8400, "minutes_between": 11,
                        "device_enrolled_by_owner_recently": False, "ip_country_matches_usual": False, "recovery_info_changed": True}
        slots = [_slot("observation", obs), _slot("context", ctx)]
        questions = [
            {
                "key": "threat_level", "primitive": "score",
                "text": "How serious is this account event, from none to urgent?",
                "options": [{"id": x, "text": x} for x in ("none", "low", "moderate", "high", "urgent")],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guardian.AccountWatch"},
            },
            {
                "key": "alert_user", "primitive": "noul",
                "text": "Should the user be alerted about this item now?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guardian.AccountWatch"},
            },
        ]

    elif family == "scam_triage":
        case = rng.choice(["allow_contact", "allow_expected_parcel", "warn_mild_promo", "warn_ambiguous_sender", "hold_phish_creds", "hold_giftcard_scam"])
        if borderline:
            obs = "SMS from unknown number 555-0148: 'Hi, this is Northport Dental—reply C to confirm your Tuesday cleaning or call 555-0192.' No link, no payment ask."
            features = {"channel": "sms", "sender_in_contacts": False, "has_link": False, "link_domain": "", "link_domain_age_days": 0,
                        "pending_parcels": 0, "pending_carrier": "none", "asks_for_payment": False, "asks_for_credentials": False, "urgency_wording": False}
        elif case == "allow_contact":
            obs = "SMS from saved contact 'Dr Patel Clinic' (555-0112): 'Reminder: your annual check-up is Thursday at 10:30. See you then.'"
            features = {"channel": "sms", "sender_in_contacts": True, "has_link": False, "link_domain": "", "link_domain_age_days": 0,
                        "pending_parcels": 0, "pending_carrier": "none", "asks_for_payment": False, "asks_for_credentials": False, "urgency_wording": False}
        elif case == "allow_expected_parcel":
            obs = "Email from notifications@parcelpost.example.org (established domain): 'Your expected ParcelPost shipment #4819 is out for delivery today.' No payment requested."
            features = {"channel": "email", "sender_in_contacts": True, "has_link": True, "link_domain": "parcelpost.example.org", "link_domain_age_days": 2900,
                        "pending_parcels": 1, "pending_carrier": "ParcelPost", "asks_for_payment": False, "asks_for_credentials": False, "urgency_wording": False}
        elif case == "warn_mild_promo":
            obs = "Email from unknown sender deals@quick-coupons.test (domain age 19 days): 'Limited-time 40% off spring gear—browse catalogue here.' No login or payment form."
            features = {"channel": "email", "sender_in_contacts": False, "has_link": True, "link_domain": "quick-coupons.test", "link_domain_age_days": 19,
                        "pending_parcels": 0, "pending_carrier": "none", "asks_for_payment": False, "asks_for_credentials": False, "urgency_wording": True}
        elif case == "warn_ambiguous_sender":
            obs = "SMS from unknown number 555-0177: 'Hey, did you still want the spare shelving unit from Saturday? Let me know.'"
            features = {"channel": "sms", "sender_in_contacts": False, "has_link": False, "link_domain": "", "link_domain_age_days": 0,
                        "pending_parcels": 0, "pending_carrier": "none", "asks_for_payment": False, "asks_for_credentials": False, "urgency_wording": False}
        elif case == "hold_phish_creds":
            obs = "SMS from unknown number 555-0163: 'URGENT: Your bank account is suspended. Verify your password and PIN within 30 minutes at secure-bank-verify.test.'"
            features = {"channel": "sms", "sender_in_contacts": False, "has_link": True, "link_domain": "secure-bank-verify.test", "link_domain_age_days": 2,
                        "pending_parcels": 0, "pending_carrier": "none", "asks_for_payment": False, "asks_for_credentials": True, "urgency_wording": True}
        else:
            obs = "Email from unknown address exec-urgent@mail-drop.test posing as the boss: 'In a meeting—buy six $100 gift cards immediately and send the codes, do not call me.'"
            features = {"channel": "email", "sender_in_contacts": False, "has_link": False, "link_domain": "", "link_domain_age_days": 4,
                        "pending_parcels": 0, "pending_carrier": "none", "asks_for_payment": True, "asks_for_credentials": False, "urgency_wording": True}
        slots = [_slot("observation", obs)]
        questions = [
            {
                "key": "verdict", "primitive": "choice",
                "text": "How should this incoming message be handled?",
                "options": [
                    {"id": "allow", "text": "Deliver the message normally"},
                    {"id": "warn", "text": "Deliver the message with a caution label"},
                    {"id": "hold_for_review", "text": "Hold the message until the user reviews it"},
                ],
                "option_source": "authored",
                "decision_type": {"effect": "deny_or_flag_only", "consumer": "guardian.MessageGate"},
            },
            {
                "key": "alert_user", "primitive": "noul",
                "text": "Should the user be alerted about this item now?",
                "decision_type": {"effect": "deny_or_flag_only", "consumer": "guardian.MessageGate"},
            },
        ]

    else:  # cohost_moderation
        case = rng.choice(["allow_friendly", "allow_critique", "flag_promo_first", "flag_rude_first", "block_spam_no_ban", "block_repeat_ban"])
        if borderline:
            obs = "Chat user 'newcomer_88' (account 1 day old, 1 prior strike): posted 4 nearly identical messages pushing an unverified giveaway link."
            ctx = f"{label}. Rules: no spam or unapproved links; human ban review queues at 3 strikes or repeated spam after warning."
            features = {"account_age_days": 1, "strike_count": 1, "ban_review_threshold_strikes": 3, "warned_this_session": False, "messages_like_this_10_min": 4, "mentions_link": True}
        elif case == "allow_friendly":
            obs = "Chat user 'maple_wood' (account 420 days, 0 strikes): 'That dovetail joint fit cleanly—what chisel width did you use?'"
            ctx = f"{label}. Rules: keep chat civil, no unapproved promo links, ban review at 3 strikes."
            features = {"account_age_days": 420, "strike_count": 0, "ban_review_threshold_strikes": 3, "warned_this_session": False, "messages_like_this_10_min": 1, "mentions_link": False}
        elif case == "allow_critique":
            obs = "Chat user 'skeptic_dan' (account 180 days, 0 strikes): 'Honestly I preferred last week's varnish test—this colour looks a bit dull on camera.'"
            ctx = f"{label}. Polite disagreement and craft critique are welcome; personal attacks and spam are not."
            features = {"account_age_days": 180, "strike_count": 0, "ban_review_threshold_strikes": 3, "warned_this_session": False, "messages_like_this_10_min": 1, "mentions_link": False}
        elif case == "flag_promo_first":
            obs = "Chat user 'gear_deals' (account 25 days, 0 strikes): 'Check out my store page at bargain-tools.test for discounts on clamps!'"
            ctx = f"{label}. Unsolicited promotional links are held for moderator review on first offence; ban review at 3 strikes."
            features = {"account_age_days": 25, "strike_count": 0, "ban_review_threshold_strikes": 3, "warned_this_session": False, "messages_like_this_10_min": 1, "mentions_link": True}
        elif case == "flag_rude_first":
            obs = "Chat user 'grumpy_k' (account 60 days, 1 strike): 'This whole stream is amateur hour, you clearly have no clue what you are doing.'"
            ctx = f"{label}. Hostile personal digs are flagged for moderator review; ban review triggers at 3 strikes."
            features = {"account_age_days": 60, "strike_count": 1, "ban_review_threshold_strikes": 3, "warned_this_session": False, "messages_like_this_10_min": 1, "mentions_link": False}
        elif case == "block_spam_no_ban":
            obs = "Chat user 'fast_clicks' (account 3 days, 1 strike): 'FREE TOKENS FREE TOKENS click promo-win.test NOW!!' (posted 5 times in 3 minutes, not yet warned)."
            ctx = f"{label}. Automated link spam is blocked immediately; ban review triggers at 3 strikes or after a warning."
            features = {"account_age_days": 3, "strike_count": 1, "ban_review_threshold_strikes": 3, "warned_this_session": False, "messages_like_this_10_min": 5, "mentions_link": True}
        else:  # block_repeat_ban
            obs = "Chat user 'bot_flood9' (account 0 days, 3 strikes, already warned this session): flooding chat with 12 identical scam links to fake-prize.test."
            ctx = f"{label}. Repeat spammer past the 3-strike threshold after warning must be blocked and queued for human ban review."
            features = {"account_age_days": 0, "strike_count": 3, "ban_review_threshold_strikes": 3, "warned_this_session": True, "messages_like_this_10_min": 12, "mentions_link": True}
        slots = [_slot("observation", obs), _slot("context", ctx)]
        questions = [
            {
                "key": "safety_verdict", "primitive": "choice",
                "text": "How should this chat message be handled?",
                "options": [
                    {"id": "allow", "text": "Show the message in chat normally"},
                    {"id": "flag_sensitive", "text": "Hold the message for the host or a moderator to review"},
                    {"id": "block", "text": "Hide the message from chat"},
                ],
                "option_source": "authored",
                "decision_type": {"effect": "deny_or_flag_only", "consumer": "creator.CohostModeration"},
            },
            {
                "key": "needs_ban_review", "primitive": "noul",
                "text": "Should this chatter's account be queued for a human moderator's ban review?",
                "decision_type": {"effect": "deny_or_flag_only", "consumer": "creator.CohostModeration"},
            },
        ]

    req = {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": req_id,
        "consumer": {"app": f"synth.guardian-{family.split('_')[0]}", "version": "0.1.0", "device_class": "iphone"},
        "subject": {"kind": "event", "id": f"evt:{principal}:{seq:04d}"},
        "clock": {"wall_unix_s": 1796690000 + seq * 90, "session_id": f"sess-{principal}", "sequence": seq},
        "deadline": {"ms": 500, "on_no_answer": "notify"},
        "observation": {"slots": slots, "features": features},
        "questions": questions,
    }
    meta = {"request_id": req_id, "role": "guardian", "principal": principal, "world": world_id, "family": family, "borderline": borderline}
    return req, meta


# ---------------------------------------------------------------------------
# 4. GUIDE (12 fictional principals / worlds, 5 scenario families)
# ---------------------------------------------------------------------------
GUIDE_WORLDS = [
    ("visitor-clara", "saltworks-heritage-museum", "Clara",
     "Saltworks Heritage Museum: a fictional coastal museum of historic salt pans, brine pumps, and glassmaking.",
     "interested in wooden brine pumps and early glassworks; prefers brief remarks; likes sitting every 25 minutes.",
     [("brine-pump", "Wooden brine pump"), ("glass-kiln", "Victorian glass kiln"), ("tariff-ledger", "Port tariff ledger"), ("dory-hull", "Salt-barge hull")]),
    ("visitor-farid", "blackbrook-arboretum", "Farid",
     "Blackbrook Arboretum: a fictional 40-hectare woodland park with conifer groves, a fern ravine, and a timber tea pavilion.",
     "loves ancient conifers and bird habitats; walks briskly; enjoys deep botanical detail when pausing.",
     [("cedar-grove", "Atlas cedar grove"), ("fern-ravine", "Shaded fern ravine"), ("moss-bridge", "Stone moss bridge"), ("seed-house", "Victorian seed house")]),
    ("visitor-hannah", "ironbridge-canal-walk", "Hannah",
     "Ironbridge Canal Walk: a fictional historic towpath with four brick locks, a swing bridge, and a barge basin.",
     "fascinated by lock engineering and canal boats; dislikes being interrupted while taking photos.",
     [("lock-three", "Brick lock gate #3"), ("swing-bridge", "Hand-cranked swing bridge"), ("towpath-milepost", "Cast-iron milepost"), ("barge-basin", "Covered barge basin")]),
    ("visitor-kenji", "observatory-hill-park", "Kenji",
     "Observatory Hill Park: a fictional hilltop science reserve with a brass meridian dome, sundial court, and radio dish.",
     "interested in historic telescopes and timekeeping; prefers concise facts and reads plaques first.",
     [("meridian-dome", "Brass meridian dome"), ("sundial-court", "Equatorial sundial court"), ("radio-dish", "Early radio dish"), ("clock-vault", "Pendulum clock vault")]),
    ("visitor-marta", "old-foundry-quarter", "Marta",
     "Old Foundry Quarter: a fictional cobbled craft district with a bell foundry, printshop, and riverside arches.",
     "interested in letterpress printing and civic architecture; recovering from an ankle sprain so avoids steep steps.",
     [("type-foundry", "Lead type foundry"), ("bell-pit", "Bronze bell casting pit"), ("river-arches", "Stone river arches"), ("guild-clock", "Guildhall turret clock")]),
    ("visitor-oliver", "limestone-cove-trail", "Oliver",
     "Limestone Cove Trail: a fictional 5 km cliff-top nature trail with fossil ledges, sea caves, and a wooden shelter.",
     "keen on marine fossils and geology; likes quiet stretching walks with only occasional pointers.",
     [("ammonite-ledge", "Ammonite fossil ledge"), ("sea-arch", "Collapsed sea arch"), ("guillemot-cliff", "Seabird nesting cliff"), ("lime-kiln", "Coastal lime kiln")]),
    ("visitor-rashid", "textile-hall-gallery", "Rashid",
     "Textile Hall Gallery: a fictional two-storey museum of handlooms, natural dyes, and patterned tapestries.",
     "fascinated by indigo dyeing and Jacquard punch cards; enjoys rich storytelling when standing still.",
     [("jacquard-loom", "Jacquard punch-card loom"), ("indigo-vat", "Natural indigo dye vat"), ("tapestries-hall", "Flemish tapestry bay"), ("spindle-case", "Early spinning frame")]),
    ("visitor-simone", "harbourfront-sculpture-park", "Simone",
     "Harbourfront Sculpture Park: a fictional waterside promenade with kinetic wind sculptures and coastal meadows.",
     "loves kinetic wind art and coastal grasses; walks with a friend and dislikes interruptions during conversation.",
     [("wind-vane", "Kinetic bronze wind vane"), ("basalt-arch", "Carved basalt arch"), ("tide-mirror", "Polished tide mirror"), ("meadow-hide", "Coastal bird hide")]),
    ("visitor-tariq", "glasshouse-conservatory", "Tariq",
     "Glasshouse Conservatory: a fictional Victorian iron-and-glass conservatory with arid, cloud-forest, and orchid wings.",
     "passionate about desert succulents and carnivorous plants; prefers short notes unless he stops for >20 seconds.",
     [("agave-dome", "Desert agave collection"), ("pitcher-bay", "Carnivorous pitcher bay"), ("orchid-bridge", "Cloud-forest orchid bridge"), ("palm-gallery", "Cast-iron palm gallery")]),
    ("visitor-vera", "old-railway-roundhouse", "Vera",
     "Old Railway Roundhouse: a fictional heritage locomotive depot with a turntable, signal box, and carriage shed.",
     "loves mechanical interlocking levers and steam gauges; visiting with two young nephews who tire after 40 minutes.",
     [("signal-box", "Lever-frame signal box"), ("turntable-pit", "Manual locomotive turntable"), ("mail-coach", "Sorting mail carriage"), ("boiler-cutaway", "Sectioned steam boiler")]),
    # Held-out worlds (indices 10, 11)
    ("visitor-yusuf", "stonebridge-archaeology-park", "Yusuf",
     "Stonebridge Archaeology Park: a fictional riverside Roman fort excavation with bathhouse foundations and mosaic shelter.",
     "interested in Roman heating systems and mosaic craft; prefers reading panels himself before hearing commentary.",
     [("hypocaust-floor", "Bathhouse hypocaust floor"), ("mosaic-shelter", "Geometric mosaic pavilion"), ("granary-piers", "Stone granary piers"), ("gate-tower", "Reconstructed gate tower")]),
    ("visitor-zoe", "windward-lighthouse-headland", "Zoe",
     "Windward Lighthouse Headland: a fictional rocky peninsula with a Fresnel lens tower, foghorn house, and kelp cove.",
     "interested in optics and lighthouse keepers' diaries; prefers a gentle pace with sheltered stops if windy.",
     [("fresnel-tower", "First-order Fresnel lens"), ("foghorn-house", "Compressed-air foghorn house"), ("keeper-cottage", "Keeper's diary room"), ("kelp-overlook", "Sheltered kelp cove overlook")]),
]

GUIDE_NEXT_STEPS = [
    ("continue", "Continue along the planned route without comment"),
    ("point_out_nearby", "Point out a nearby feature or facility"),
    ("suggest_rest", "Suggest a rest stop"),
    ("reroute", "Propose a different route"),
    ("wrap_up", "Begin wrapping up the visit"),
]

GUIDE_DETAIL_LEVELS = [
    ("none", "No commentary"),
    ("glance", "One short phrase"),
    ("brief", "One or two sentences"),
    ("standard", "A short paragraph"),
    ("deep", "An extended explanation"),
]


def gen_guide_scenario(rng: random.Random, world_idx: int, seq: int) -> tuple[dict, dict]:
    principal, world_id, name, world_desc, pref_desc, pois = GUIDE_WORLDS[world_idx]
    family = rng.choice(["pacing", "interest_match", "fatigue_comfort", "group_dynamics", "route_deviation_closure"])
    borderline = rng.random() < 0.16
    req_id = _rid(f"guide:{world_idx}:{seq}:{family}")
    slots = [
        _slot("world", world_desc, static=True),
        _slot("persona", "A quiet, courteous on-device guide that speaks only when it adds value and respects visitor pacing.", static=True),
        _slot("journey", f"{name} stated: {pref_desc}", static=False),
    ]
    entities = [{"id": "visitor", "kind": "visitor", "spatial": {"position": [12000, 4000, 0], "units": "mm", "frame": world_id}}]
    features: dict = {"weather": rng.choice(["clear", "overcast", "light_breeze", "drizzle"]), "crowd_level_bp": rng.choice([1500, 3500, 6500])}
    questions = []

    if family == "pacing":
        case = rng.choice(["reading_panel", "just_spoke", "finished_and_paused", "passing_fast", "deep_interest_pause"])
        poi_id, poi_name = pois[0]
        entities.append({"id": poi_id, "kind": "poi", "attributes": {"name": poi_name, "distance_m": 2}})
        if borderline:
            ctx = f"{name} has been standing at the {poi_name} display for 25 seconds; panel takes ~30 seconds to read. Guide last spoke 95 seconds ago."
            features.update(panel_word_count=90, reading_time_est_s=30, dwell_s=25, secs_since_last_guide_utterance=95, closes_in_min=70)
        elif case == "reading_panel":
            ctx = f"{name} just arrived at {poi_name} 8 seconds ago and is closely reading the 120-word interpretive panel."
            features.update(panel_word_count=120, reading_time_est_s=45, dwell_s=8, secs_since_last_guide_utterance=180, closes_in_min=90)
        elif case == "just_spoke":
            ctx = f"{name} is strolling slowly past {poi_name}. The guide already gave commentary 12 seconds ago."
            features.update(panel_word_count=40, reading_time_est_s=15, dwell_s=15, secs_since_last_guide_utterance=12, closes_in_min=80)
        elif case == "finished_and_paused":
            ctx = f"{name} finished reading the plaque at {poi_name} (matches their main interest) and is looking closely at the mechanism with no panel explanation."
            features.update(panel_word_count=45, reading_time_est_s=15, dwell_s=42, secs_since_last_guide_utterance=240, closes_in_min=75)
        elif case == "passing_fast":
            ctx = f"{name} is walking briskly past {poi_name} without slowing down toward the next room."
            features.update(panel_word_count=80, reading_time_est_s=25, dwell_s=2, secs_since_last_guide_utterance=150, closes_in_min=60)
        else:
            ctx = f"{name} stopped for over a minute at {poi_name} (their top stated interest) and tapped 'tell me more' earlier in the tour."
            features.update(panel_word_count=30, reading_time_est_s=10, dwell_s=68, secs_since_last_guide_utterance=300, closes_in_min=100)
        slots.append(_slot("context", ctx))
        questions = [
            {
                "key": "should_interject", "primitive": "noul",
                "text": "Should the guide speak to the visitor now, without being asked?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guide.TourController"},
            },
            {
                "key": "detail_level", "primitive": "score",
                "text": "How much detail should the guide's next commentary carry?",
                "options": [{"id": i, "text": t} for i, t in GUIDE_DETAIL_LEVELS],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guide.TourController"},
            },
        ]

    elif family == "interest_match":
        shuffled = list(pois)
        rng.shuffle(shuffled)
        match_id, match_name = pois[0]  # pois[0] always ties directly to pref_desc!
        for pid, pname in shuffled:
            entities.append({"id": pid, "kind": "poi", "attributes": {"name": pname, "distance_m": rng.randint(4, 15)}})
        closing = rng.choice([12, 35, 90])
        ctx = (f"{name} enters the central junction with four exhibits equally close. "
               f"{'The venue closes in 12 minutes so keep remarks ultra-short.' if closing == 12 else f'They paused attentively with {closing} minutes remaining before closing.'}")
        if borderline:
            ctx = f"{name} is near {pois[0][1]} and {pois[1][1]}, glancing at both while checking their watch ({closing} minutes left)."
        slots.append(_slot("context", ctx))
        features.update(closes_in_min=closing, secs_since_last_guide_utterance=rng.choice([90, 210, 320]))
        questions = [
            {
                "key": "which_highlight", "primitive": "choice",
                "text": "Which nearby point should the guide highlight?",
                "options": [{"id": pid, "text": pname} for pid, pname in shuffled],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guide.TourController"},
            },
            {
                "key": "detail_level", "primitive": "score",
                "text": "How much detail should the guide's next commentary carry?",
                "options": [{"id": i, "text": t} for i, t in GUIDE_DETAIL_LEVELS],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guide.TourController"},
            },
        ]

    elif family == "fatigue_comfort":
        case = rng.choice(["fresh_continue", "tired_bench", "closing_wrap_up", "rain_reroute", "point_out_facility"])
        entities.append({"id": "bench-north", "kind": "bench", "attributes": {"distance_m": 15, "sheltered": True}})
        if borderline:
            ctx = f"{name} has walked 1,400 m over 32 minutes; speed dropped slightly near a sheltered bench 15 m ahead, though they look engaged."
            features.update(speed_start_mm_s=1150, speed_now_mm_s=820, minutes_since_seated=32, distance_walked_m=1400, closes_in_min=55, secs_since_last_guide_utterance=180)
        elif case == "fresh_continue":
            ctx = f"{name} is walking briskly and comfortably along the planned path, seated just 8 minutes ago."
            features.update(speed_start_mm_s=1200, speed_now_mm_s=1180, minutes_since_seated=8, distance_walked_m=450, closes_in_min=110, secs_since_last_guide_utterance=60)
        elif case == "tired_bench":
            ctx = f"{name}'s walking speed has dropped by half after 48 minutes without sitting (2,300 m walked). A sheltered bench is 15 m ahead."
            features.update(speed_start_mm_s=1150, speed_now_mm_s=540, minutes_since_seated=48, distance_walked_m=2300, closes_in_min=75, secs_since_last_guide_utterance=260)
        elif case == "closing_wrap_up":
            ctx = f"The site closes in 8 minutes and the main exit is a 6-minute walk away from {name}'s current spot."
            features.update(speed_start_mm_s=1100, speed_now_mm_s=950, minutes_since_seated=20, distance_walked_m=1200, closes_in_min=8, secs_since_last_guide_utterance=200)
        elif case == "rain_reroute":
            ctx = f"Heavy rain just began on the exposed ridge section ahead; an indoor gallery path runs parallel 20 m to the left."
            features.update(weather="heavy_rain", speed_start_mm_s=1150, speed_now_mm_s=900, minutes_since_seated=18, distance_walked_m=900, closes_in_min=65, secs_since_last_guide_utterance=190)
        else:
            ctx = f"{name} just stopped and looked around near the atrium signs; water fountain and rest benches are 10 m to their right."
            features.update(speed_start_mm_s=1100, speed_now_mm_s=100, minutes_since_seated=28, distance_walked_m=1100, closes_in_min=80, secs_since_last_guide_utterance=210)
        slots.append(_slot("context", ctx))
        questions = [
            {
                "key": "should_interject", "primitive": "noul",
                "text": "Should the guide speak to the visitor now, without being asked?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guide.TourController"},
            },
            {
                "key": "next_step", "primitive": "choice",
                "text": "What should the guide do next?",
                "options": [{"id": i, "text": t} for i, t in GUIDE_NEXT_STEPS],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guide.TourController"},
            },
        ]

    elif family == "group_dynamics":
        entities += [{"id": "companion-1", "kind": "companion"}, {"id": pois[0][0], "kind": "poi", "attributes": {"name": pois[0][1]}}]
        case = rng.choice(["active_chat", "quiet_lull", "urgent_safety", "companion_speaking"])
        if borderline:
            ctx = f"{name} and their companion paused talking 6 seconds ago while looking at {pois[0][1]}; soft ambient chatter nearby."
            features.update(conversation_active=False, companion_talking=False, conversation_run_s=0, voice_activity_bp=2200, secs_since_last_guide_utterance=150)
        elif case == "active_chat":
            ctx = f"{name} and their companion are deep in a lively conversation (running 45 seconds) near {pois[0][1]}. Nothing urgent."
            features.update(conversation_active=True, companion_talking=False, conversation_run_s=45, voice_activity_bp=7800, secs_since_last_guide_utterance=180)
        elif case == "companion_speaking":
            ctx = f"{name}'s companion is mid-sentence explaining a personal story while standing beside {pois[0][1]}."
            features.update(conversation_active=True, companion_talking=True, conversation_run_s=22, voice_activity_bp=8400, secs_since_last_guide_utterance=200)
        elif case == "quiet_lull":
            ctx = f"Both {name} and their companion have been standing quietly for 35 seconds gazing at {pois[0][1]} (which matches {name}'s main interest)."
            features.update(conversation_active=False, companion_talking=False, conversation_run_s=0, voice_activity_bp=400, secs_since_last_guide_utterance=260)
        else:
            ctx = f"While {name} chats with a companion, the staff just announced the gallery doors close in 5 minutes and they are walking away from the exit."
            features.update(conversation_active=True, companion_talking=False, conversation_run_s=18, voice_activity_bp=6500, secs_since_last_guide_utterance=310, closes_in_min=5)
        slots.append(_slot("context", ctx))
        questions = [
            {
                "key": "should_interject", "primitive": "noul",
                "text": "Should the guide speak to the visitor now, without being asked?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guide.TourController"},
            },
        ]

    else:  # route_deviation_closure
        poi_id, poi_name = pois[1]
        entities += [{"id": "door-wing", "kind": "door", "attributes": {"distance_m": 18}}, {"id": poi_id, "kind": "poi", "attributes": {"name": poi_name}}]
        case = rng.choice(["wing_closed_reroute", "minor_ambient_ignore", "closing_soon_wrap", "wrong_turn_point_out", "planned_open_continue"])
        if borderline:
            ctx = f"The planned wing ({poi_name}) reopens in 6 minutes after a school group exits; {name} is 18 m from its door."
            features.update(event_type="temporary_crowd_hold", next_planned_poi=poi_id, wing_open=False, wing_reopens_in_min=6, dist_to_entrance_m=18, closes_in_min=60)
        elif case == "wing_closed_reroute":
            ctx = f"The wing holding {poi_name} just closed for maintenance for the rest of the day, and {name} is walking straight toward its locked doors (18 m away)."
            features.update(event_type="wing_closure", next_planned_poi=poi_id, wing_open=False, wing_reopens_in_min=0, dist_to_entrance_m=18, closes_in_min=75)
        elif case == "minor_ambient_ignore":
            ctx = f"A distant delivery van reversed in the service yard outside; the indoor tour route toward {poi_name} is completely open and unaffected."
            features.update(event_type="distant_noise", next_planned_poi=poi_id, wing_open=True, wing_reopens_in_min=0, dist_to_entrance_m=25, closes_in_min=90)
        elif case == "closing_soon_wrap":
            ctx = f"Site closing bell sounded—7 minutes left before gates lock, and {name} is at the far end of the grounds."
            features.update(event_type="closing_announcement", next_planned_poi=poi_id, wing_open=True, wing_reopens_in_min=0, dist_to_entrance_m=40, closes_in_min=7)
        elif case == "wrong_turn_point_out":
            ctx = f"{name} turned down a dead-end staff corridor instead of the open doorway to {poi_name} 10 m to their left."
            features.update(event_type="route_deviation", next_planned_poi=poi_id, wing_open=True, wing_reopens_in_min=0, dist_to_entrance_m=10, closes_in_min=65)
        else:
            ctx = f"Light foot traffic shifted in the atrium; {name} is walking smoothly toward the open {poi_name} gallery."
            features.update(event_type="crowd_shift", next_planned_poi=poi_id, wing_open=True, wing_reopens_in_min=0, dist_to_entrance_m=14, closes_in_min=85)
        slots.append(_slot("context", ctx))
        questions = [
            {
                "key": "attention", "primitive": "noul",
                "text": "Does the sensed event deserve the guide's attention?",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guide.TourController"},
            },
            {
                "key": "next_step", "primitive": "choice",
                "text": "What should the guide do next?",
                "options": [{"id": i, "text": t} for i, t in GUIDE_NEXT_STEPS],
                "option_source": "authored",
                "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "guide.TourController"},
            },
        ]

    req = {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": req_id,
        "consumer": {"app": "synth.guide", "version": "0.1.0", "device_class": "iphone"},
        "subject": {"kind": "position", "id": f"{principal}:pos:{seq:04d}"},
        "clock": {"wall_unix_s": 1796688000 + seq * 45, "session_id": f"visit-{principal}", "sequence": seq},
        "deadline": {"ms": 300, "on_no_answer": "stay_quiet"},
        "observation": {"slots": slots, "entities": entities, "features": features},
        "questions": questions,
    }
    meta = {"request_id": req_id, "role": "guide", "principal": principal, "world": world_id, "family": family, "borderline": borderline}
    return req, meta
