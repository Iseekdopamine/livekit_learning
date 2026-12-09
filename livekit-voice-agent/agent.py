import json
import logging
import os
import secrets
from dataclasses import dataclass

import aiohttp
from dotenv import load_dotenv
from livekit import agents
from livekit.agents import (
    APIConnectOptions,
    Agent,
    AgentServer,
    AgentSession,
    AgentTask,
    ConversationItemAddedEvent,
    JobContext,
    RunContext,
    ToolError,
    function_tool,
    inference,
    llm,
    room_io,
    stt,
    tts,
)
from livekit.agents.llm import ChatMessage
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.plugins import noise_cancellation, sarvam

load_dotenv()

# ---------------------------------------------------------------------------
# Environment variables (.env locally; load them as secrets for the deployed agent):
#   SARVAM_API_KEY      required
#   TICKET_WEBHOOK_URL  optional: where callback requests are sent
#                       (a Slack-style incoming webhook, or any endpoint that accepts JSON)
#   RECORD_BY_DEFAULT   optional: "true" records sessions that arrive without consent
#                       metadata. For your own test calls only.
# ---------------------------------------------------------------------------
logger = logging.getLogger("telenetix-agent")

# Sarvam's plugin logs every partial transcript at DEBUG: noisy, and it stores caller speech in logs
logging.getLogger("livekit.plugins.sarvam.log").setLevel(logging.INFO)

# Speech recognition language. "hi-IN" works for Hindi and Hinglish.
# Try "auto" if English-only callers get poor transcripts.
STT_LANGUAGE = "hi-IN"

# ---------------------------------------------------------------------------
# Recording policy. LiveKit fixes recording when the session starts, so consent
# must be known BEFORE the agent joins (web form / phone menu -> job metadata
# like {"recording_consent": true}). With no metadata, fall back to this default.
# ---------------------------------------------------------------------------
RECORD_BY_DEFAULT = os.getenv("RECORD_BY_DEFAULT", "false").strip().lower() in ("1", "true", "yes")
TICKET_WEBHOOK_URL = os.getenv("TICKET_WEBHOOK_URL", "").strip()


def _should_record(ctx: JobContext) -> bool:
    try:
        metadata = json.loads(ctx.job.metadata or "{}")
    except (json.JSONDecodeError, TypeError):
        return RECORD_BY_DEFAULT
    consent = metadata.get("recording_consent") if isinstance(metadata, dict) else None
    return consent if isinstance(consent, bool) else RECORD_BY_DEFAULT


# ---------------------------------------------------------------------------
# Knowledge base & domain keyterms
# STARTER CONTENT: generic first-line checks. Replace with steps from the product manuals.
# ---------------------------------------------------------------------------
LOGIN = {
    "keywords": ["login", "log in", "sign in", "password", "locked", "access"],
    "steps": [
        "Log out completely, close the browser tab, and log in again.",
        "Check that the username and password are typed correctly and Caps Lock is off.",
        "If it still fails, ask the caller's admin to confirm the account is active and has the right permissions.",
    ],
}
AUDIO = {
    "keywords": ["audio", "sound", "hear", "voice", "microphone", "headset", "speaker", "echo", "mute"],
    "steps": [
        "Check that the headset is plugged in and selected as both the input and output device.",
        "Allow microphone access for the site in the browser settings.",
        "Close other apps that may be using the microphone, then reload the page.",
    ],
}
CONNECTION = {
    "keywords": ["slow", "lag", "disconnect", "connection", "internet", "network", "loading", "freez", "hang", "timeout"],
    "steps": [
        "Check that the internet connection is working and stable.",
        "Reload the page, or try a different browser.",
        "If it keeps happening, note the time and ask a human support engineer to check the server.",
    ],
}
DATA = {
    "keywords": ["report", "recording", "missing", "empty", "not found", "no data", "export", "download", "playback"],
    "steps": [
        "Check that the date range and filters are set correctly.",
        "Check that the logged-in user has permission to view this data.",
        "Reload the page and try again.",
    ],
}

KNOWLEDGE_BASE = {
    "TxContact": [LOGIN, AUDIO, CONNECTION],
    "TxHelpdesk": [LOGIN, CONNECTION],
    "TxDialer": [LOGIN, AUDIO, CONNECTION],
    "TxSmartQConsole": [LOGIN, CONNECTION],
    "TxReport": [LOGIN, DATA, CONNECTION],
    "TxRecord": [LOGIN, AUDIO, DATA, CONNECTION],
}

TELENETIX_KEYTERMS = ["Telenetix", *KNOWLEDGE_BASE.keys()]


def _normalize(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


PRODUCT_LOOKUP = {_normalize(name): name for name in KNOWLEDGE_BASE}


def _find_product(spoken_name: str) -> str | None:
    key = _normalize(spoken_name)
    if len(key) < 4:
        return None
    for normalized_name, name in PRODUCT_LOOKUP.items():
        if key == normalized_name or key in normalized_name:
            return name
    return None


# ---------------------------------------------------------------------------
# Escalation: callback details task and ticket creation
# ---------------------------------------------------------------------------
@dataclass
class CallbackDetails:
    caller_name: str
    callback_number: str


class CollectCallbackDetails(AgentTask[CallbackDetails | None]):
    """Takes over the conversation, collects name + number, returns them (or None if declined)."""

    def __init__(self, chat_ctx=None) -> None:
        super().__init__(
            instructions=(
                "You are collecting contact details so a human Telenetix support engineer "
                "can call the caller back. "
                "Ask for the caller's name, then a callback phone number, one at a time. "
                "Read the phone number back digit by digit and wait for a clear yes before recording it. "
                "If the caller corrects you, ask again. "
                "Reply in the language the caller uses: Hindi, English or Hinglish. "
                "Keep replies under 2 sentences."
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=(
                "Ask for the caller's name in one short sentence. If you have already told the caller "
                "that a callback is being arranged, do not say it again."
            )
        )

    @function_tool()
    async def record_callback_details(
        self,
        context: RunContext,
        caller_name: str,
        callback_number: str,
    ) -> None:
        """Record the caller's name and callback number once the caller has confirmed the number.

        Args:
            caller_name: The caller's name.
            callback_number: The confirmed callback phone number, digits only.
        """
        self.complete(CallbackDetails(caller_name=caller_name, callback_number=callback_number))

    @function_tool()
    async def caller_declined(self) -> None:
        """Use this if the caller does not want to share contact details or no longer wants a callback."""
        self.complete(None)


class TicketDeliveryError(Exception):
    """The ticket could not be delivered to the support team."""


async def _create_support_ticket(product: str, issue_summary: str, details: CallbackDetails) -> str:
    """Send the callback request to TICKET_WEBHOOK_URL and return the ticket reference.

    Without a webhook this runs in DEMO mode: the request is only logged and nobody is notified.
    To integrate TxHelpdesk, change the payload below to what its API or email-to-ticket address expects.
    """
    reference = f"TKT-{secrets.randbelow(1_000_000):06d}"

    if not TICKET_WEBHOOK_URL:
        logger.warning(
            "TICKET (DEMO: TICKET_WEBHOOK_URL not set, nobody was notified) | ref=%s | product=%s | "
            "summary=%s | caller=%s | number ends in %s",
            reference, product, issue_summary, details.caller_name, details.callback_number[-4:],
        )
        return reference

    payload = {
        "text": (
            f"New callback request {reference}\n"
            f"Product: {product}\n"
            f"Issue: {issue_summary}\n"
            f"Caller: {details.caller_name}\n"
            f"Callback number: {details.callback_number}"
        )
    }
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as http:
            async with http.post(TICKET_WEBHOOK_URL, json=payload) as resp:
                resp.raise_for_status()
    except Exception as exc:
        # Never log the exception text: it can contain the webhook URL
        logger.error(
            "TICKET FAILED | ref=%s | error=%s | status=%s",
            reference, type(exc).__name__, getattr(exc, "status", None),
        )
        raise TicketDeliveryError(type(exc).__name__) from exc

    logger.info(
        "TICKET SENT | ref=%s | product=%s | caller=%s | number ends in %s",
        reference, product, details.caller_name, details.callback_number[-4:],
    )
    return reference


# ---------------------------------------------------------------------------
# Main Agent: Telenetix tech support (Hindi, English, Hinglish)
# ---------------------------------------------------------------------------
class Assistant(Agent):
    def __init__(self, recording: bool = True) -> None:
        super().__init__(
            instructions=(
                "You are a friendly, patient voice support assistant for Telenetix, "
                "a company that provides contact center software. "
                "You help customers and their agents with Telenetix products: "
                "TxContact (the contact center platform), TxHelpdesk (ticketing), TxDialer (outbound dialing), "
                "TxSmartQConsole (queue and admin console), TxReport (reports), and TxRecord (call recording). "
                "First find out which product the caller is using and what exactly is going wrong, "
                "asking one short question at a time. "
                "Once you know the product and the problem, call the lookup_troubleshooting_steps tool "
                "and guide the caller through the steps it returns, one step at a time, "
                "waiting for them to confirm each one. "
                "Only give troubleshooting steps that come from the tool. "
                "Never guess product features or settings you are not sure about; say you will check with the team instead. "
                "For server, licensing, installation or billing issues, or anything you cannot solve, "
                "offer a callback from a human support engineer, and call the request_human_callback tool "
                "if the caller agrees. "
                "If the caller asks for a human or a manager, call request_human_callback straight away. "
                "You are an AI assistant: never pretend to be a human or a manager, "
                "and never promise a callback time. "
                "Reply in the same language the caller uses: Hindi, English, or a natural Hinglish mix. "
                "Write Hindi words in Devanagari script, but keep product names and technical terms like "
                "login, dialer, queue, report, recording and password in English. "
                "Keep replies under 3 sentences."
            ),
        )
        self._recording = recording

    async def on_enter(self) -> None:
        greeting = "नमस्ते! Welcome to Telenetix support. "
        if self._recording:
            greeting += "This call may be recorded for quality and training purposes. "
        greeting += "How can I help you today?"
        await self.session.say(greeting, allow_interruptions=False)

    @function_tool()
    async def lookup_troubleshooting_steps(
        self,
        context: RunContext,
        product: str,
        issue: str,
    ) -> dict:
        """Look up approved troubleshooting steps for a Telenetix product problem.

        Call this once the caller has said which product they use and what is wrong.
        Only give the caller steps that this tool returns.

        Args:
            product: The Telenetix product, such as TxContact, TxHelpdesk, TxDialer,
                TxSmartQConsole, TxReport or TxRecord.
            issue: A short description of the problem in English, for example
                "cannot log in" or "no sound in headset", even if the caller spoke Hindi.
        """
        logger.info("TOOL lookup_troubleshooting_steps | product=%s | issue=%s", product, issue)

        product_name = _find_product(product)
        if product_name is None:
            raise ToolError(
                f"Unknown product: {product}. Known products: {', '.join(KNOWLEDGE_BASE)}. "
                "Ask the caller which Telenetix product they mean."
            )

        issue_text = issue.lower()
        steps: list[str] = []
        for entry in KNOWLEDGE_BASE[product_name]:
            if any(keyword in issue_text for keyword in entry["keywords"]):
                for step in entry["steps"]:
                    if step not in steps:
                        steps.append(step)

        if not steps:
            raise ToolError(
                f"No fix on file for '{issue}' on {product_name}. Do not guess and do not mention "
                "tools or step lists. Tell the caller in your own words that you will check with the team, "
                "and offer a callback from a human support engineer. Only call request_human_callback "
                "if the caller agrees."
            )

        return {"product": product_name, "steps": steps}

    @function_tool()
    async def request_human_callback(
        self,
        context: RunContext,
        product: str,
        issue_summary: str,
    ) -> dict:
        """Arrange a callback from a human support engineer and create a support ticket.

        Use this when the caller asks for a human or a manager, or when the caller agrees to a callback
        because the issue cannot be solved with the troubleshooting steps. The tool collects the caller's
        name and phone number itself, so do not ask for them first.

        Args:
            product: The Telenetix product involved, or "unknown" if the caller did not say.
            issue_summary: One or two sentences in English describing the problem and what was already tried.
        """
        logger.info("TOOL request_human_callback | product=%s | summary=%s", product, issue_summary)

        # The task takes over the conversation until it completes, then returns its result.
        details = await CollectCallbackDetails(
            chat_ctx=self.chat_ctx.copy(exclude_instructions=True),
        )

        if details is None:
            return {
                "status": "declined",
                "instruction": (
                    "The caller chose not to leave contact details, so no ticket was created. "
                    "Tell them politely that they can contact Telenetix support directly."
                ),
            }

        # From here the request is being saved and confirmed: don't let a stray "okay" cut it off.
        try:
            context.disallow_interruptions()
        except RuntimeError:
            pass  # this turn was already interrupted; carry on without the protection

        try:
            reference = await _create_support_ticket(_find_product(product) or product, issue_summary, details)
        except TicketDeliveryError:
            return {
                "status": "ticket_failed",
                "instruction": (
                    "The request could not be saved. Apologise in one short sentence and ask the caller "
                    "to contact Telenetix support directly. Do not promise a callback."
                ),
            }

        return {
            "status": "ticket_created",
            "ticket_reference": reference,
            "spoken_reference": " ".join(reference.split("-")[1]),
            "instruction": (
                "In at most two short sentences: read the ticket number from spoken_reference digit by digit "
                "and say that a human support engineer will follow up. Do not promise a specific time."
            ),
        }


def _availability_logger(kind: str):
    """Log when a fallback adapter marks a provider unavailable, or when it recovers."""

    def _handler(ev) -> None:
        provider = getattr(ev, kind, None)
        logger.warning(
            "FALLBACK | %s %s | available=%s",
            kind.upper(), getattr(provider, "label", provider), getattr(ev, "available", None),
        )

    return _handler


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    recording = _should_record(ctx)

    if not TICKET_WEBHOOK_URL:
        logger.warning(
            "TICKET_WEBHOOK_URL is not set: callback requests are only logged and nobody is notified. "
            "Do not use with real callers."
        )

    # Pre-create and prewarm Sarvam TTS so the first utterance skips TLS handshake latency
    sarvam_tts = sarvam.TTS(
        model="bulbul:v4-flash",
        target_language_code="hi-IN",
        speaker="ritu_hi_customer",
        speech_sample_rate=24000,
        pace=0.95,
        min_buffer_size=30,
        output_audio_codec="linear16",
    )
    sarvam_tts.prewarm()

    @sarvam_tts.on("metrics_collected")
    def _on_tts_metrics(m):
        if getattr(m, "type", "") != "tts_metrics":
            return
        logger.info(
            "TTS | ttfb=%s s | connection_reused=%s | acquire_time=%s s | cancelled=%s",
            getattr(m, "ttfb", None),
            getattr(m, "connection_reused", None),
            getattr(m, "acquire_time", None),
            getattr(m, "cancelled", None),
        )

    # Tighten connection timeouts so FallbackAdapter switches quickly if a provider stalls
    conn_options = SessionConnectOptions(
        stt_conn_options=APIConnectOptions(timeout=5.0),
        tts_conn_options=APIConnectOptions(max_retry=1, timeout=5.0),
        llm_conn_options=APIConnectOptions(max_retry=1, timeout=8.0),
        max_unrecoverable_errors=3,
    )

    # LLM: Sarvam 105B Conversations primary, OpenAI + Gemini backups
    llm_adapter = llm.FallbackAdapter(
        [
            sarvam.LLM(model="sarvam-105b-conversations"),
            inference.LLM(model="openai/gpt-4.1-mini"),
            inference.LLM(model="google/gemini-2.5-flash"),
        ],
        attempt_timeout=6.0,
    )
    # STT: Sarvam Saaras v4 realtime primary, Deepgram Nova-3 backup
    stt_adapter = stt.FallbackAdapter(
        [
            sarvam.STTRealtime(
                model="saaras:v4",
                language=STT_LANGUAGE,
                mode="codemix",
                stream_type="fast",
                keyterms=TELENETIX_KEYTERMS,
            ),
            inference.STT.from_model_string("deepgram/nova-3:multi"),
        ]
    )
    # TTS: Sarvam Bulbul v4 Flash primary, Cartesia Hindi backup
    tts_adapter = tts.FallbackAdapter(
        [
            sarvam_tts,
            inference.TTS(
                model="cartesia/sonic-3.6",
                voice="4877b818-c7fe-4c89-b1cf-eadf8e23da72",
                language="hi",
            ),
        ]
    )

    llm_adapter.on("llm_availability_changed", _availability_logger("llm"))
    stt_adapter.on("stt_availability_changed", _availability_logger("stt"))
    tts_adapter.on("tts_availability_changed", _availability_logger("tts"))

    session = AgentSession(
        stt=stt_adapter,
        llm=llm_adapter,
        tts=tts_adapter,
        # No local VAD: Sarvam STT's server-side VAD controls turn-taking
        vad=None,
        turn_handling={
            "turn_detection": "stt",
            "endpointing": {"mode": "fixed", "min_delay": 0.2, "max_delay": 2.0},
            "interruption": {
                "enabled": True,
                "mode": "vad",
                "min_words": 1,
                "false_interruption_timeout": 1.3,
                "resume_false_interruption": True,
            },
            "preemptive_generation": {"enabled": True},
        },
        user_away_timeout=30.0,
        conn_options=conn_options,
    )

    @session.on("error")
    def _on_session_error(ev):
        err = getattr(ev, "error", ev)
        logger.error("SESSION ERROR | %s: %s", type(err).__name__, err)

    @session.on("agent_false_interruption")
    def _on_false_interruption(ev):
        logger.warning("FALSE INTERRUPTION | resumed=%s", getattr(ev, "resumed", None))

    @session.on("user_state_changed")
    def _on_user_state_changed(ev):
        if ev.new_state == "away":
            session.generate_reply(
                instructions=(
                    "The caller has been silent for a while. In one short sentence, check whether they "
                    "are still there or need more time, in the language they have been using."
                )
            )

    @session.on("conversation_item_added")
    def _on_conversation_item_added(ev: ConversationItemAddedEvent):
        if not isinstance(ev.item, ChatMessage):
            return
        m = ev.item.metrics
        if ev.item.role == "user":
            logger.info(
                "USER turn | transcription delay: %s s | end-of-turn delay: %s s",
                m.get("transcription_delay"),
                m.get("end_of_turn_delay"),
            )
        elif ev.item.role == "assistant":
            logger.info(
                "AGENT turn | e2e latency (TTFA): %s s | LLM TTFT: %s s | TTS TTFB: %s s",
                m.get("e2e_latency"),
                m.get("llm_node_ttft"),
                m.get("tts_node_ttfb"),
            )

    async def log_usage():
        for u in session.usage.model_usage:
            logger.info(
                "USAGE | %s/%s | input tokens: %s | output tokens: %s | characters: %s | audio seconds: %s",
                u.provider,
                u.model,
                getattr(u, "input_tokens", None),
                getattr(u, "output_tokens", None),
                getattr(u, "characters_count", None),
                getattr(u, "audio_duration", None),
            )

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=Assistant(recording=recording),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=noise_cancellation.BVC(),
            ),
        ),
        record=recording,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agents.cli.run_app(server)