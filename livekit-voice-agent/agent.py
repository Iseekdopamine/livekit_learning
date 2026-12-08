import json
import logging
import uuid
from dataclasses import dataclass

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, AgentTask, JobContext, TurnHandlingOptions, room_io
from livekit.agents import llm, stt, tts, inference
from livekit.agents import ConversationItemAddedEvent, RunContext, ToolError, function_tool
from livekit.agents.llm import ChatMessage
from livekit.plugins import noise_cancellation, silero

load_dotenv()

# Our own logger, so our metrics, tool and ticket lines are easy to spot in the terminal
logger = logging.getLogger("telenetix-agent")

# ---------------------------------------------------------------------------
# Recording policy. LiveKit fixes recording when the session starts, so consent
# must be known BEFORE the agent joins (phone menu / web form -> job metadata).
# True = record when no metadata arrives (fine for your own test calls).
# Set to False before real customers call.
# ---------------------------------------------------------------------------
RECORD_BY_DEFAULT = True


def _should_record(ctx: JobContext) -> bool:
    # The caller's journey should pass {"recording_consent": true} or {"recording_consent": false}
    try:
        metadata = json.loads(ctx.job.metadata or "{}")
    except (json.JSONDecodeError, TypeError):
        return RECORD_BY_DEFAULT
    consent = metadata.get("recording_consent") if isinstance(metadata, dict) else None
    return consent if isinstance(consent, bool) else RECORD_BY_DEFAULT


# ---------------------------------------------------------------------------
# Knowledge base: the only troubleshooting steps the agent may give callers.
# STARTER CONTENT: generic first-line checks only. Replace or extend these with
# the real steps from the Telenetix product manuals.
# An entry matches when any of its keywords appears in the issue description.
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


def _normalize(text: str) -> str:
    # "TX help desk" -> "txhelpdesk": lowercase and keep only letters and digits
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
# Escalation: a task that collects callback details, and a ticket stub.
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
                "Tell the caller you will arrange a callback from a human support engineer, "
                "and ask for their name."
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


def _create_support_ticket(product: str, issue_summary: str, details: CallbackDetails) -> str:
    """STUB: nothing is sent to the support team yet.

    Replace the body with a real call (TxHelpdesk API, email-to-ticket, Slack...).
    When you do, call context.disallow_interruptions() just before it so the caller
    cannot cut the request off halfway.
    """
    reference = f"TKT-{uuid.uuid4().hex[:8].upper()}"
    logger.info(
        "TICKET (STUB, not sent anywhere) | ref=%s | product=%s | summary=%s | caller=%s | number ends in %s",
        reference,
        product,
        issue_summary,
        details.caller_name,
        details.callback_number[-4:],
    )
    return reference


# Agent personality: Telenetix tech support, Hindi + English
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
        # session.say() speaks fixed text, which is what you want for a notice
        greeting = "नमस्ते! Welcome to Telenetix support. "
        if self._recording:
            greeting += "This call may be recorded for quality and training purposes. "
        greeting += "How can I help you today?"
        await self.session.say(greeting)

    # The @function_tool decorator registers this method as a tool the LLM can call.
    # The docstring is what the LLM reads to decide when and how to use it.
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
        # Copying the chat context without the instructions keeps the history but drops the main prompt.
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

        reference = _create_support_ticket(product, issue_summary, details)
        return {
            "status": "ticket_created",
            "ticket_reference": reference,
            "instruction": (
                "Tell the caller the ticket reference and that a human support engineer will follow up. "
                "Do not promise a specific time."
            ),
        }


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    # Decide recording BEFORE the session starts: LiveKit can't change it mid-call
    recording = _should_record(ctx)

    # Load VAD once so it can be reused
    vad = silero.VAD.load()

    session = AgentSession(
        # LLM with fallback: OpenAI primary, Gemini backup
        llm=llm.FallbackAdapter(
            [
                inference.LLM(model="openai/gpt-4.1-mini"),
                inference.LLM(model="google/gemini-2.5-flash"),
            ]
        ),
        # STT with fallback: both understand Hindi, English and Hinglish (multi mode)
        stt=stt.FallbackAdapter(
            [
                inference.STT.from_model_string("deepgram/nova-3:multi"),
                inference.STT(model="deepgram/flux-general-multi", language="multi"),
            ]
        ),
        # TTS with fallback: Cartesia Hindi voice primary, Inworld backup
        tts=tts.FallbackAdapter(
            [
                inference.TTS(
                    model="cartesia/sonic-3.6",
                    voice="4877b818-c7fe-4c89-b1cf-eadf8e23da72",
                    language="hi",
                ),
                inference.TTS.from_model_string("inworld/inworld-tts-1"),
            ]
        ),
        vad=vad,
        # Semantic turn detection (built into the SDK, runs on LiveKit Inference).
        # Preemptive generation is already on by default in this SDK version,
        # so no extra flag is needed.
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
        ),
        # MCP servers: not used yet. If Telenetix exposes TxHelpdesk or the CRM through
        # an MCP server, add mcp_servers=[mcp.MCPServerHTTP(url="...")] here.
    )

    # --- Metrics: per-turn latency ---
    # Fires every time a message (the caller's or the agent's) is added to the conversation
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

    # --- Metrics: usage summary when the session ends ---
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
                noise_cancellation=noise_cancellation.BVC(),  # Background voice cancellation
            ),
        ),
        record=recording,  # fixed for the whole session
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agents.cli.run_app(server)