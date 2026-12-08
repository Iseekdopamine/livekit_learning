import logging

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, TurnHandlingOptions, room_io
from livekit.agents import llm, stt, tts, inference
from livekit.agents import ConversationItemAddedEvent, RunContext, ToolError, function_tool
from livekit.agents.llm import ChatMessage
from livekit.plugins import noise_cancellation, silero

load_dotenv()

# Our own logger, so our metrics and tool lines are easy to spot in the terminal
logger = logging.getLogger("telenetix-agent")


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


# Agent personality: Telenetix tech support, Hindi + English
class Assistant(Agent):
    def __init__(self) -> None:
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
                "politely offer to raise a ticket and connect the caller to a human support engineer. "
                "Reply in the same language the caller uses: Hindi, English, or a natural Hinglish mix. "
                "Write Hindi words in Devanagari script, but keep product names and technical terms like "
                "login, dialer, queue, report, recording and password in English. "
                "Keep replies under 3 sentences."
            ),
        )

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
                f"No approved steps found for '{issue}' on {product_name}. "
                "Do not guess. Tell the caller you will check with the team "
                "and offer to connect them to a human support engineer."
            )

        return {"product": product_name, "steps": steps}


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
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
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=noise_cancellation.BVC(),  # Background voice cancellation
            ),
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agents.cli.run_app(server)