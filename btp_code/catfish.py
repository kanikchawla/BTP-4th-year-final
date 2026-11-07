"""
catfish.py - Catfish-style dissent check (Wang et al., 2025, arXiv:2505.21503),
re-implemented on top of MDAgents without editing MDAgents' code.

Modes (CFG.catfish):
  none       - plain MDAgents
  moderator  - a critic reviews the draft final decision of every tier
               (basic: lightweight critique; intermediate: tone scaled by team
               agreement; advanced: cross-team critic) and the decision maker
               may revise once.
  team       - a 'Catfish Critic' is added as an extra member of every
               intermediate (MDT) debate; its vote is excluded from the majority.
  both       - team + moderator  (the paper's full design)

Every intervention is logged in LEDGER.catfish_events with the draft and final
letter, so evaluate.py can count helpful flips (wrong->right) and harmful flips
(right->wrong).
"""
from collections import Counter
import re

CATFISH_ROLE = "catfish critic"


def is_catfish_role(role):
    """True only for the Catfish Critic recruited INTO the MDT debate."""
    return role is not None and role.strip().lower() == CATFISH_ROLE


def team_catfish_system_prompt():
    return ("You are the Catfish Critic: a senior clinician placed in the team to prevent premature, "
            "unexamined agreement ('silent agreement'). Whenever the other experts converge quickly, rely on "
            "shallow evidence, or ignore a plausible alternative option, you MUST speak up: name the weakest "
            "assumption, the overlooked differential or contraindication, and ask a direct question. Choose your "
            "tone from the level of agreement: MILD (reflective prompt) if agents are starting to converge on thin "
            "evidence, MODERATE (targeted probing questions) if conclusions lack supporting evidence, STRONG "
            "(explicit challenge) if agreement is rapid and uncritical. Start each intervention with 'Tone: <MILD|"
            "MODERATE|STRONG>'. Be constructive and evidence-based; do not argue for an option you believe is wrong "
            "just to disagree. When asked whether you want to talk to an expert, answer 'yes' if any of the above "
            "applies.")


def maybe_add_team_catfish(message, reply):
    """Append a Catfish Critic to the MDT recruited by MDAgents' intermediate tier.
    MDAgents parses lines like '6. Role - Description - Hierarchy: Independent'
    (the description must not contain '-'). Returns the (possibly) modified reply."""
    from backend import CFG
    if CFG.catfish not in ("team", "both") or "You can recruit" not in message:
        return reply
    n = len([l for l in reply.split("\n") if re.match(r"\s*\d+\.", l)]) + 1
    return reply.rstrip() + (
        f"\n{n}. Catfish Critic - A senior clinician who deliberately challenges premature consensus "
        f"and overlooked differentials - Hierarchy: Independent")


def _tone_from_agreement(letters, silent):
    letters = [l for l in letters if l]
    if not letters:
        return "moderate"
    top = Counter(letters).most_common(1)[0][1] / len(letters)
    if top == 1.0 and silent:
        return "strong"       # unanimous without any discussion = classic silent agreement
    if top == 1.0:
        return "moderate"
    if top >= 0.6:
        return "mild"
    return "mild"


def _critic_prompt(tier, question, draft, context, tone):
    roles = {
        "basic": "You review a single clinician's answer for overlooked differentials, contraindications or misread details.",
        "intermediate": "You review a multidisciplinary team's decision for premature consensus.",
        "advanced": "You are a free-roaming cross-team critic: adopt whichever specialist persona is most useful and review the integrated teams' decision.",
    }
    return (f"CATFISH-REVIEW\n{roles[tier]}\n\nQuestion:\n{question}\n\n"
            f"Team context:\n{context}\n\nDraft final decision:\n{draft}\n\n"
            f"Suggested tone given the level of agreement: {tone.upper()}.\n"
            "Decide whether an intervention is warranted. Reply in exactly this format:\n"
            "Join: YES or NO\nTone: MILD, MODERATE or STRONG\nCritique: <at most 6 sentences>\n"
            "Suggested answer: (<letter>) or 'same'")


def final_decision(agent, message):
    """Called from BackboneAgent.temp_responses for the final decision of each tier."""
    from backend import CFG, LEDGER, BackboneAgent, extract_letter
    draft = agent.ask(message, CFG.final_temperature)

    tier = {"medical expert": "basic", "Moderator": "intermediate",
            "decision maker": "advanced"}.get(agent.role)
    team_mode = CFG.catfish in ("team", "both")
    mod_mode = CFG.catfish in ("moderator", "both")

    if tier == "intermediate" and team_mode:
        # Catfish vote must not count in the majority vote.
        draft = agent.ask("Reminder: the 'catfish critic' is a designated devil's advocate. Do NOT count its answer "
                          "as a vote, but weigh its arguments. Restate your final answer in the same format "
                          "(Answer: X) ...).", CFG.final_temperature)
    if not (mod_mode and tier):
        return draft

    from backend import silent_agreement
    silent = silent_agreement()
    letters = [l for _, l in (LEDGER.agent_finals or LEDGER.initial_opinions)]
    tone = "mild" if tier == "basic" else ("strong" if tier == "advanced" and silent else _tone_from_agreement(letters, silent))
    context = "; ".join(f"{r}: {l}" for r, l in (LEDGER.agent_finals or LEDGER.initial_opinions)) or "(single agent)"

    critic = BackboneAgent("You are the Catfish Agent, a constructive dissent checker in a clinical team.", "catfish judge")
    verdict = critic.ask(_critic_prompt(tier, message[-6000:], draft, context, tone), CFG.final_temperature)
    joined = bool(re.search(r"join\s*[:：]\s*\**\s*yes", verdict, re.I))
    final = draft
    if joined:
        crit = verdict.split("Critique:", 1)[-1].strip() if "Critique:" in verdict else verdict
        final = agent.ask("A designated critic (Catfish Agent) raised the following concern about your draft decision:\n"
                          f"{crit}\n\nRe-examine the case. Keep your answer if the concern is not valid, change it if it "
                          "is. Give your final answer in the format 'Answer: X) ...'.", CFG.final_temperature)
    LEDGER.catfish_events.append(dict(
        tier=tier, tone=tone, joined=joined, silent=silent,
        draft=extract_letter(draft), final=extract_letter(final)))
    return final
