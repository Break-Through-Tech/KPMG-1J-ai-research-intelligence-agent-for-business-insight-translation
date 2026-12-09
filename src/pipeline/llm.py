# LLM client used to generate summaries from retrieved research
#
# Groq is the default and uses the same model and settings as Lakshmee's
# summarization testing (src/summarization/README.md). Its free tier allows 8,000
# tokens a minute, less than a summary prompt with the results and limitations
# passages (about 9,000-12,000), so it needs a paid Groq plan for full runs.
# NVIDIA (free trial, larger limits), Gemini and OpenAI (paid) are available with --provider.

import os
import re
import time


# provider -> where to send requests, which key to read, default model
PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_variable": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_variable": "GEMINI_API_KEY",
        "model": "gemini-3.8-flash",
    },
    # free trial API at build.nvidia.com; large enough per-minute limits for the longer
    # prompts with results and limitations passages, which Groq's free tier rejects.
    # Nemotron Ultra kept numbers exact and cited every point in testing (~2 min a question);
    # --model openai/gpt-oss-20b is faster (~20 s) but less careful
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "key_variable": "NVIDIA_API_KEY",
        "model": "nvidia/nemotron-3-ultra-550b-a55b",
    },
    # paid API at platform.openai.com. GPT-5 and o-series models only accept their
    # default temperature, so it's left out of their requests; other models still get it
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_variable": "OPENAI_API_KEY",
        "model": "gpt-5-mini",
        "default_temperature_models": ("gpt-5", "o1", "o3", "o4"),
    },
}

DEFAULT_PROVIDER = "groq"
DEFAULT_MODEL = PROVIDERS[DEFAULT_PROVIDER]["model"]

# Waits (seconds) when a rate limit error doesn't say how long to wait
BACKOFF_SECONDS = [15, 30, 60, 120, 120]

# Phrases in a rate limit error that mean the daily quota is used up,
# which waiting a few minutes won't fix
# (Groq: "tokens per day (TPD)", Gemini: "...RequestsPerDayPerProject...")
DAILY_LIMIT_MARKERS = ["per day", "TPD", "RPD", "PerDay"]


def load_env_file(path=".env"):
    """
    Read KEY=value lines from a git-ignored .env file into the environment, so an
    API key doesn't have to be exported in every terminal. Variables that are
    already set win. Spaces around = and quotes around the value are allowed.
    """
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if key and value:
            os.environ.setdefault(key, value)


def is_daily_limit(message):
    return any(marker.lower() in message.lower() for marker in DAILY_LIMIT_MARKERS)


def is_out_of_credit(error):
    """
    OpenAI answers 429 with code insufficient_quota when the account has no credit
    or hit its billing cap, which retrying won't fix. Matched on the code, not the
    message: Gemini's per-minute limit also says "You exceeded your current quota".
    """
    return getattr(error, "code", None) == "insufficient_quota" or "insufficient_quota" in str(error)


def retry_wait_seconds(error, attempt):
    """
    How long to wait before retrying a rate limited request: the provider's
    retry-after header, else the wait named in the message (Groq: "Please try
    again in 1m2.5s", Gemini: "retryDelay': '34s'"), else a fixed backoff.
    """
    response = getattr(error, "response", None)
    header = response.headers.get("retry-after") if response is not None else None

    try:
        return float(header)
    except (TypeError, ValueError):
        pass

    message = str(error)

    match = (
        re.search(r"(?:try again|retry) in (?:(\d+)m)?([\d.]+)s", message)
        or re.search(r"retryDelay\W+(?:(\d+)m)?([\d.]+)s", message)
    )

    if match:
        minutes = int(match.group(1) or 0)
        return minutes * 60 + float(match.group(2))

    return BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]


class LLM:

    def __init__(
        self,
        provider=DEFAULT_PROVIDER,
        model=None,
        temperature=0.1,
        max_tokens=4096,
        reasoning_effort="low",
        max_retries=5,
        sleep=time.sleep
    ):
        if provider not in PROVIDERS:
            raise ValueError(
                f"Unknown provider {provider!r}, choose from {', '.join(PROVIDERS)}"
            )

        settings = PROVIDERS[provider]

        self.provider = provider
        self.model = model or settings["model"]
        # None leaves temperature out, for models that only accept their default
        fixed = settings.get("default_temperature_models", ())
        self.temperature = None if self.model.startswith(fixed) else temperature
        # gpt-oss and Gemini are reasoning models: their hidden reasoning
        # counts toward max_tokens, so 1500 cut off most 5-paper summaries
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

        # "length" means the response hit max_tokens and was cut off
        self.last_finish_reason = None
        self.last_usage = None

        # Free tiers limit tokens/requests per minute, so a rate limited
        # request is retried after a wait (sleep is swappable for tests)
        self.max_retries = max_retries
        self.sleep = sleep

        load_env_file()
        key_variable = settings["key_variable"]
        api_key = os.environ.get(key_variable)

        if not api_key:
            raise RuntimeError(
                f"{key_variable} is not set. Export it before running "
                f"the pipeline, e.g. export {key_variable}=..."
            )

        # Imported here so the rest of the pipeline works without openai installed
        from openai import OpenAI

        # The client's own retries are turned off so generate() controls the waits
        self.client = OpenAI(
            api_key=api_key,
            base_url=settings["base_url"],
            max_retries=0
        )

    def generate(self, system_prompt, user_prompt):
        """
        Send one system + user prompt and return the response text.
        """

        response = self._create_with_retries(system_prompt, user_prompt)

        self.last_finish_reason = response.choices[0].finish_reason

        # tokens the provider counted for this call, for comparing prompt sizes
        usage = getattr(response, "usage", None)
        self.last_usage = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        } if usage is not None else None

        text = response.choices[0].message.content

        if text is None or not text.strip():
            raise RuntimeError("The LLM returned an empty response")

        return text.strip()

    def _create_with_retries(self, system_prompt, user_prompt):
        """
        Call the API, waiting and retrying on per-minute rate limits.
        A daily limit stops at once, since waiting won't help.
        """
        from openai import RateLimitError

        for attempt in range(self.max_retries + 1):
            # reasoning_effort=None leaves it out, for models that don't accept it
            extra = (
                {"reasoning_effort": self.reasoning_effort}
                if self.reasoning_effort else {}
            )
            if self.temperature is not None:
                extra["temperature"] = self.temperature

            try:
                return self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    max_completion_tokens=self.max_tokens,
                    **extra
                )

            except RateLimitError as error:
                if is_out_of_credit(error):
                    raise RuntimeError(
                        f"The {self.provider} account for this API key has no credit left. "
                        "Add credit or raise the billing limit, or switch with --provider."
                    ) from error

                if is_daily_limit(str(error)):
                    raise RuntimeError(
                        f"The daily {self.provider} limit for this API key is used up. "
                        "Rerun later (benchmark runs continue where they stopped), "
                        "use another key, or switch with --provider."
                    ) from error

                if attempt == self.max_retries:
                    raise

                wait = retry_wait_seconds(error, attempt) + 1
                print(f"Rate limited, waiting {wait:.0f}s "
                      f"(attempt {attempt + 1}/{self.max_retries})")
                self.sleep(wait)


# Earlier name, kept so existing code and notebooks keep working
GroqLLM = LLM


def add_llm_arguments(parser):
    """The LLM options, shared by the pipeline CLI and the web app so they stay the same."""
    parser.add_argument(
        "--provider",
        choices=list(PROVIDERS),
        default=DEFAULT_PROVIDER,
        help="LLM service: groq (GROQ_API_KEY, default), "
             "nvidia (NVIDIA_API_KEY, free key at build.nvidia.com), gemini (GEMINI_API_KEY) "
             "or openai (OPENAI_API_KEY, paid)"
    )
    parser.add_argument(
        "--model",
        help=", ".join(f"{name}: {settings['model']}" for name, settings in PROVIDERS.items())
             + " by default"
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="times to wait and retry a rate limited request"
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high", "none"],
        default="low",
        help="none leaves the setting out, for models that don't accept it"
    )


def llm_from_args(args):
    """An LLM from the options add_llm_arguments added. Fails fast if the API key is missing."""
    return LLM(
        provider=args.provider,
        model=args.model,
        max_tokens=args.max_tokens,
        reasoning_effort=None if args.reasoning_effort == "none" else args.reasoning_effort,
        max_retries=args.max_retries
    )
