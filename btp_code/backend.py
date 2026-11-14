"""
backend.py - one place that decides WHICH LLM answers every call made by MDAgents.

Why this file exists
--------------------
The official MDAgents code (github.com/mitmedialab/MDAgents) silently ignores
--model in several places: the complexity check is hard-coded to 'gpt-3.5',
the recruiters and every ICT team member to 'gpt-4o-mini', and the Agent class
maps 'gpt-4'/'gpt-4o' to 'gpt-4o-mini'. If you only change --model, most calls
still go to OpenAI and your "Indian-LLM backbone" results are not what they claim.

`BackboneAgent` below keeps exactly the same interface as MDAgents' `Agent`
(__init__, chat, temp_responses) but sends EVERY call to the backbone chosen in
configure(). run_experiment.py swaps it in with `utils.Agent = BackboneAgent`,
so the MDAgents source does not need to be edited.

It also (a) counts API calls / tokens per question, (b) records each agent's
yes/no participation (for the Silent-Agreement rate), and (c) hosts the
Catfish dissent-check hooks (see catfish.py).
"""
import os
import re
import time
import random
import hashlib

# --------------------------------------------------------------------------
# Backbone registry. All of these speak the OpenAI chat-completions protocol.
# --------------------------------------------------------------------------
BACKBONES = {
    # Indian LLMs
    "sarvam-30b":  dict(base_url="https://api.sarvam.ai/v1", key_env="SARVAM_API_KEY",
                        model="sarvam-30b", sarvam=True),
    "sarvam-105b": dict(base_url="https://api.sarvam.ai/v1", key_env="SARVAM_API_KEY",
                        model="sarvam-105b", sarvam=True),
    # Western backbone used in the main runs (Anthropic API, official SDK). Haiku 5.5 rejects
    # non-default temperature, so temperature is not sent; thinking stays at the API default.
    "claude-haiku-5-5": dict(key_env="ANTHROPIC_API_KEY", model="claude-haiku-5-5", anthropic=True),
    # Self-hosted with vLLM:  vllm serve krutrim-ai-labs/Krutrim-2-instruct --port 8000
    "krutrim-2":   dict(base_url_env="VLLM_URL", base_url="http://localhost:8000/v1",
                        key_env=None, model="krutrim-ai-labs/Krutrim-2-instruct"),
    # Western control with the SAME architecture/size as Krutrim-2 (Krutrim-2 is
    # continually pre-trained from Mistral-NeMo-12B), so Krutrim-2 vs this model
    # isolates the effect of Indic pre-training.
    "mistral-nemo-12b": dict(base_url_env="VLLM_URL", base_url="http://localhost:8000/v1",
                             key_env=None, model="mistralai/Mistral-Nemo-Instruct-2407"),
    # Western API backbones
    # GPT-4o-mini is reached through OpenRouter (OpenAI-compatible gateway; no direct OpenAI key).
    # Same model weights as OpenAI's gpt-4o-mini; provider pinned to OpenAI below.
    "gpt-4o-mini": dict(base_url="https://openrouter.ai/api/v1", key_env="OPENROUTER_API_KEY",
                        model="openai/gpt-4o-mini", openrouter="OpenAI"),
    # Free Western open-weights model (NVIDIA, 550B MoE / 55B active, reasoning on by default) via
    # OpenRouter's free tier: 20 requests/min and 50 (or 1000 after a $10 purchase) requests/day.
    "nemotron-3-ultra": dict(base_url="https://openrouter.ai/api/v1", key_env="OPENROUTER_API_KEY",
                             model="nvidia/nemotron-3-ultra-550b-a55b:free", openrouter="Nvidia"),
    "gpt-4o":      dict(base_url=None, key_env="OPENAI_API_KEY", model="gpt-4o"),
    # Offline fake model for dry runs / debugging (no API key, no cost)
    "mock": dict(mock=True),
}


class Config:
    backbone = "mock"
    catfish = "none"            # none | moderator | team | both
    chat_temperature = 0.7      # same for every backbone (provider defaults differ!)
    final_temperature = 0.0     # used for the final decision, as in MDAgents
    # 8192 (was 2048): sarvam-105b reasons by default and its hidden reasoning counts against
    # max_tokens; at 2048 many calls ended with finish_reason=length and EMPTY content (dev set).
    max_tokens = 8192
    system_suffix = ""          # e.g. language/format instructions
    fix_silent_none = True      # see BackboneAgent.temp_responses
    fix_advanced_reports = True
    seed = 0


CFG = Config()
_CLIENT = None
_SPEC = None


def configure(backbone, **kw):
    """Select the backbone and options. Call once before running questions."""
    global _CLIENT, _SPEC
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone}. Choose from {list(BACKBONES)}")
    CFG.backbone = backbone
    for k, v in kw.items():
        setattr(CFG, k, v)
    _SPEC = BACKBONES[backbone]
    if _SPEC.get("mock"):
        _CLIENT = None
        return
    if _SPEC.get("anthropic"):
        import anthropic
        if not os.environ.get(_SPEC["key_env"]):
            raise RuntimeError(f"Set the environment variable {_SPEC['key_env']}")
        _CLIENT = anthropic.Anthropic(max_retries=0)   # retries are done in complete()
        return
    from openai import OpenAI
    base_url = os.getenv(_SPEC.get("base_url_env", ""), _SPEC.get("base_url"))
    key = os.environ.get(_SPEC["key_env"], "") if _SPEC.get("key_env") else "EMPTY"
    if _SPEC.get("key_env") and not key:
        raise RuntimeError(f"Set the environment variable {_SPEC['key_env']}")
    headers = {"api-subscription-key": key} if _SPEC.get("sarvam") else None
    _CLIENT = OpenAI(api_key=key, base_url=base_url, default_headers=headers)


# --------------------------------------------------------------------------
# Per-question ledger (cost + behaviour logging)
# --------------------------------------------------------------------------
class Ledger:
    def reset(self, qid=None):
        self.qid = qid
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.errors = 0
        self.reasoning_tokens = 0   # hidden reasoning tokens (subset of completion_tokens)
        self.length_cutoffs = 0     # calls that stopped with finish_reason == "length"
        self.empty_replies = 0      # calls whose visible content was empty
        self.participation = []     # (role, said_yes)
        self.initial_opinions = []  # (role, letter)
        self.agent_finals = []      # (role, letter)
        self.team_reports = []      # ICT team-lead reports
        self.final_texts = []       # every final-decision output, last one = answer
        self.catfish_events = []    # dicts, see catfish.py
        self.agents = []            # every BackboneAgent created for this question
        self.difficulty_raw = None


LEDGER = Ledger()
LEDGER.reset()

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def _clean(text):
    """Remove hidden reasoning blocks that some reasoning models return inline."""
    text = _THINK.sub("", text or "")
    if "</think>" in text:             # unterminated opening tag case
        text = text.split("</think>")[-1]
    return text.strip()


def _merge_roles(messages):
    """Mistral-family chat templates (Krutrim-2, Mistral-NeMo) reject two
    consecutive messages with the same role; merge them defensively."""
    out = []
    for m in messages:
        if out and out[-1]["role"] == m["role"] and m["role"] != "system":
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append(dict(m))
    return out


def _complete_anthropic(messages):
    """One Anthropic Messages API call (system prompt goes in the top-level `system` field)."""
    msgs = _merge_roles(messages)
    system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
    rest = [m for m in msgs if m["role"] != "system"]
    if not rest or rest[0]["role"] != "user":
        rest.insert(0, {"role": "user", "content": "(start)"})
    kw = {"system": system} if system else {}
    r = _CLIENT.messages.create(model=_SPEC["model"], max_tokens=CFG.max_tokens, messages=rest, **kw)
    LEDGER.prompt_tokens += r.usage.input_tokens or 0
    LEDGER.completion_tokens += r.usage.output_tokens or 0   # includes (hidden) thinking tokens
    if r.stop_reason == "max_tokens":
        LEDGER.length_cutoffs += 1
    text = _clean("".join(b.text for b in r.content if b.type == "text"))
    if not text:
        LEDGER.empty_replies += 1
    return text


class BackboneUnavailable(RuntimeError):
    """A call failed after all retries (quota exhausted, rate limit, outage, bad key...)."""


_KEYLIKE = re.compile(r"sk[-_][A-Za-z0-9_\-*]{6,}")


def _redact(msg):
    """Error messages end up in *.trace.log; never let (partial) API keys in."""
    for env in ("SARVAM_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        k = os.environ.get(env)
        if k:
            msg = msg.replace(k, "<redacted>")
    return _KEYLIKE.sub("<redacted>", msg)


def complete(messages, temperature):
    """Single chat-completion call with retries; returns cleaned text."""
    LEDGER.calls += 1
    if _SPEC is None or _SPEC.get("mock"):
        reply = mock_reply(messages)
        LEDGER.prompt_tokens += sum(len(m["content"]) for m in messages) // 4
        LEDGER.completion_tokens += len(reply) // 4
        return reply
    if LEDGER.errors:   # an earlier call of this question already failed for good: don't burn quota
        raise BackboneUnavailable("an earlier call for this question failed")
    extra = {}
    effort = os.getenv("SARVAM_REASONING_EFFORT")
    if _SPEC.get("sarvam") and effort:
        extra["extra_body"] = {"reasoning_effort": None if effort.lower() == "none" else effort}
    if _SPEC.get("openrouter"):
        # Always serve from one named provider, never a fallback, so every call is the same deployment.
        extra["extra_body"] = {"provider": {"order": [_SPEC["openrouter"]], "allow_fallbacks": False}}
    for attempt in range(6):
        try:
            if _SPEC.get("anthropic"):
                return _complete_anthropic(messages)
            r = _CLIENT.chat.completions.create(
                model=_SPEC["model"], messages=_merge_roles(messages),
                temperature=temperature, max_tokens=CFG.max_tokens, **extra)
            if r.usage is not None:
                LEDGER.prompt_tokens += r.usage.prompt_tokens or 0
                LEDGER.completion_tokens += r.usage.completion_tokens or 0
                det = getattr(r.usage, "completion_tokens_details", None)
                LEDGER.reasoning_tokens += (getattr(det, "reasoning_tokens", 0) or 0) if det else 0
            if r.choices[0].finish_reason == "length":
                LEDGER.length_cutoffs += 1
            text = _clean(r.choices[0].message.content)
            if not text:
                LEDGER.empty_replies += 1
            return text
        except Exception as e:  # rate limits, timeouts, 5xx
            last = e
            wait = min(60, 2 ** attempt) + random.random()
            print(f"[backend] call failed ({type(e).__name__}: {_redact(str(e))}); retry in {wait:.0f}s")
            time.sleep(wait)
    LEDGER.errors += 1
    # Do NOT return a fake reply: it would be scored as a wrong answer and, because the question is then
    # marked done, never retried. run_experiment.py aborts the run instead (rerun the command to resume).
    raise BackboneUnavailable(f"{type(last).__name__}: {_redact(str(last))[:300]}")


# --------------------------------------------------------------------------
# Answer / label extraction (shared with evaluate.py)
# --------------------------------------------------------------------------
_ANS_PATTERNS = [
    r"(?:final\s+)?answer\s*(?:is)?\s*[:：]?\s*\(?\**\s*((?-i:[A-E]))\b",
    r"उत्तर\s*[:：]?\s*\(?((?-i:[A-E]))\b",
    r"\(((?-i:[A-E]))\)",
    r"\b((?-i:[A-E]))\)",
    r"option\s*\(?((?-i:[A-E]))\b",
]


def extract_letter(text):
    if text is None:
        return None
    if isinstance(text, dict):            # MDAgents returns {temperature: text}
        text = " ".join(str(v) for v in text.values())
    text = str(text)
    for pat in _ANS_PATTERNS:
        hits = re.findall(pat, text, flags=re.I)
        if hits:
            return hits[-1].upper() if pat.startswith("(?:final") else hits[0].upper()
    return None


# --------------------------------------------------------------------------
# Drop-in replacement for MDAgents' Agent
# --------------------------------------------------------------------------
POLL_PREFIX = "Given the opinions from other medical experts in your team, please indicate whether you want to talk"
FINAL_PREFIX = "Now that you've interacted with other medical experts"
INITIAL_PREFIX = "Given the examplers, please return your answer"
TEAM_REPORT_PREFIX = "The gathered investigation from your"


class BackboneAgent:
    def __init__(self, instruction, role, examplers=None, model_info=None, img_path=None):
        from catfish import is_catfish_role, team_catfish_system_prompt
        self.instruction = instruction
        self.role = role
        self.model_info = CFG.backbone          # ignore the hard-coded model names
        self.img_path = img_path
        LEDGER.agents.append(self)
        system = team_catfish_system_prompt() if is_catfish_role(role) else instruction
        self.messages = [{"role": "system", "content": system + CFG.system_suffix}]
        if examplers is not None:
            for ex in examplers:
                self.messages.append({"role": "user", "content": ex["question"]})
                self.messages.append({"role": "assistant", "content": ex["answer"] + "\n\n" + ex["reason"]})

    # ---- plain multi-turn chat ------------------------------------------------
    def chat(self, message, img_path=None, chat_mode=True):
        self.messages.append({"role": "user", "content": message})
        reply = complete(self.messages, CFG.chat_temperature)
        if self.role == "recruiter":
            from catfish import maybe_add_team_catfish
            reply = maybe_add_team_catfish(message, reply)
        self.messages.append({"role": "assistant", "content": reply})
        self._observe(message, reply)
        return reply

    def ask(self, message, temperature):
        """Internal helper used by the Catfish hooks."""
        self.messages.append({"role": "user", "content": message})
        reply = complete(self.messages, temperature)
        self.messages.append({"role": "assistant", "content": reply})
        return reply

    # ---- final decision (MDAgents calls this exactly once per tier) ----------
    def temp_responses(self, message, img_path=None):
        import catfish
        if self.role == "Moderator" and CFG.fix_silent_none and "\nNone\n" in message:
            # MDAgents quirk: final answers are only collected if EVERY turn of a round had
            # at least one speaker; otherwise the moderator is shown 'None'. We instead
            # (a) ask each expert for its post-discussion answer if any discussion took
            # place, or (b) use the initial opinions if the team was completely silent.
            # Applied identically to all experimental conditions.
            if any(y for _, y in LEDGER.participation):
                q = message.rsplit("Question: ", 1)[-1]
                experts = {r for r, _ in LEDGER.participation}
                lines = []
                for a in LEDGER.agents:
                    if a.role in experts:
                        lines.append(f"({a.role}): " + a.chat(
                            f"{FINAL_PREFIX} so far, remind your expertise and the comments from other experts "
                            f"and make your final answer to the given question:\n{q}\nAnswer: "))
                ops = "\n".join(lines)
            else:
                ops = "\n".join(f"({r}): Answer {l}" for r, l in LEDGER.initial_opinions)
            message = message.replace("\nNone\n", "\n" + ops + "\n")
        if self.role == "decision maker" and CFG.fix_advanced_reports and LEDGER.team_reports:
            # MDAgents bug: the final ICT decision only sees the initial-assessment
            # team's report; give it every team's report.
            reports = "\n\n".join(f"[Team report {i+1}]\n{r}" for i, r in enumerate(LEDGER.team_reports))
            message = message.replace("Investigation:\n", "Investigation:\n" + reports + "\n\n", 1)
        reply = catfish.final_decision(self, message)   # = plain answer if catfish disabled
        LEDGER.final_texts.append(reply)
        return {0.0: reply}

    # ---- logging of debate behaviour -----------------------------------------
    def _observe(self, message, reply):
        from catfish import is_catfish_role
        if message.startswith(POLL_PREFIX) and not is_catfish_role(self.role):
            LEDGER.participation.append((self.role, "yes" in reply.lower()[:20]))
        elif message.startswith(INITIAL_PREFIX) and not is_catfish_role(self.role):
            LEDGER.initial_opinions.append((self.role, extract_letter(reply)))
        elif message.startswith(FINAL_PREFIX) and not is_catfish_role(self.role):
            LEDGER.agent_finals.append((self.role, extract_letter(reply)))
        elif message.startswith(TEAM_REPORT_PREFIX):
            LEDGER.team_reports.append(reply)


def silent_agreement():
    """Silent Agreement (Wang et al., 2025): during the whole MDT debate no
    (non-catfish) expert ever chose to talk to another expert.
    Returns None for questions that never reached the MDT debate."""
    polled = LEDGER.participation
    if not polled:
        return None
    return not any(y for _, y in polled)


def silent_first_poll():
    """Auxiliary: nobody volunteered in the FIRST poll (before any catfish effect)."""
    polled = LEDGER.participation
    if not polled:
        return None
    k = len({r for r, _ in polled})
    return not any(y for _, y in polled[:k])


# --------------------------------------------------------------------------
# Robust complexity check (MDAgents' parser checks 'basic' first, so
# "this is not basic, it is intermediate" is classified as basic, and it can
# return None, which crashes / reuses the previous answer in main.py).
# --------------------------------------------------------------------------
def determine_difficulty(question, difficulty="adaptive"):
    if difficulty != "adaptive":
        return difficulty
    prompt = (f"Now, given the medical query as below, you need to decide the difficulty/complexity of it:\n{question}.\n\n"
              "Please indicate the difficulty/complexity of the medical query among below options:\n"
              "1) basic: a single medical agent can output an answer.\n"
              "2) intermediate: number of medical experts with different expertise should dicuss and make final decision.\n"
              "3) advanced: multiple teams of clinicians from different departments need to collaborate with each other to make final decision.\n\n"
              "End your reply with one line exactly in the form 'Difficulty: basic', 'Difficulty: intermediate' or 'Difficulty: advanced'.")
    agent = BackboneAgent("You are a medical expert who conducts initial assessment and your job is to decide the difficulty/complexity of the medical query.", "medical expert")
    reply = agent.chat(prompt)
    LEDGER.difficulty_raw = reply
    m = re.findall(r"difficulty\s*[:：]\s*\**\s*(basic|intermediate|advanced)", reply, re.I)
    if m:
        return m[-1].lower()
    m = re.findall(r"\b(basic|intermediate|advanced)\b", reply, re.I)
    return m[-1].lower() if m else "intermediate"


# --------------------------------------------------------------------------
# Mock model: deterministic fake answers so the whole pipeline can be tested
# for free (python run_experiment.py --backbone mock ...).
# --------------------------------------------------------------------------
def mock_reply(messages):
    last = messages[-1]["content"]
    h = int(hashlib.md5((last + str(len(messages))).encode()).hexdigest(), 16)
    letter = "ABCD"[h % 4]
    if "decide the difficulty" in last:
        return "Difficulty: " + ["basic", "intermediate", "advanced"][h % 3]
    if "You can recruit" in last:
        return ("1. Cardiologist - Focuses on heart disease. - Hierarchy: Independent\n"
                "2. Pulmonologist - Focuses on lung disease. - Hierarchy: Independent\n"
                "3. Internist - Focuses on adult medicine. - Hierarchy: Independent")
    if "organize 3 MDTs" in last:
        return ("Group 1 - Initial Assessment Team (IAT)\nMember 1: Internist (Lead) - general medicine\nMember 2: Radiologist - imaging\n\n"
                "Group 2 - Diagnostic Evidence Team (DET)\nMember 1: Pathologist (Lead) - labs\nMember 2: Cardiologist - heart\n\n"
                "Group 3 - Final Review and Decision Team (FRDT)\nMember 1: Senior Consultant (Lead) - oversight\nMember 2: Clinical Decision Specialist - synthesis")
    if last.startswith(POLL_PREFIX):
        return "yes" if h % 10 < 3 else "no"
    if "Enter the number of the expert" in last:
        return "1"
    if "CATFISH-REVIEW" in last:
        return f"Join: {'YES' if h % 2 else 'NO'}\nTone: moderate\nCritique: The team has not excluded option {letter}.\nSuggested answer: ({letter})"
    return f"Reasoning: mock.\nAnswer: ({letter}) mock option"
