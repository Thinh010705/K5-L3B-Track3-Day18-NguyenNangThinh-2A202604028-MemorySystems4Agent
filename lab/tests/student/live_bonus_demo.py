"""Optional B3 demo with synthetic data; four live model calls when configured.

Run only after configuring a provider and accepting its possible API cost.
This file is not collected by the offline pytest suite.
"""

from dataclasses import replace
import os
from pathlib import Path
import sys
import tempfile
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "lab/src"))

from agent_advanced import AdvancedAgent  # noqa: E402
from agent_baseline import BaselineAgent  # noqa: E402
from benchmark import recall_points  # noqa: E402
from config import load_config  # noqa: E402


def main() -> None:
    introduction = "Mình tên là Lan Anh. Mình đang sống ở Huế."
    question = "Tên mình và nơi mình đang sống là gì?"
    expected = ["Lan Anh", "Huế"]

    with tempfile.TemporaryDirectory(prefix="memory-live-demo-") as directory:
        temporary_root = Path(directory)
        with patch.dict(os.environ, {"LAB_STATE_DIR": str(temporary_root / "config")}):
            base_config = load_config(ROOT)
        if not base_config.live_mode or not os.getenv("LLM_MODEL"):
            raise SystemExit("Live mode is off. Configure LLM_PROVIDER, LLM_MODEL, credentials, and LAB_FORCE_OFFLINE=0.")

        print(f"Provider: {base_config.model.provider}; model: {base_config.model.model_name}")
        print("Synthetic demo: two calls per live agent; no real user data.")
        print("| Agent | Mode | Recall | Agent tokens | Prompt tokens | Profile bytes | Response |")
        print("| --- | --- | ---: | ---: | ---: | ---: | --- |")
        for agent_name, agent_class in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            for mode in ("Offline", "Live"):
                config = replace(base_config, state_dir=temporary_root / f"{agent_name.lower()}-{mode.lower()}")
                agent = agent_class(config, force_offline=(mode == "Offline"))
                if mode == "Live" and config.model.provider == "openai":
                    # Avoid the host's optional HTTP compression decoder in this demo.
                    agent.langchain_agent.root_client._client.headers["Accept-Encoding"] = "identity"
                    options = {"max_tokens": 128}
                    if config.model.model_name == "gpt-6-luna":
                        options["reasoning_effort"] = "none"
                    agent.langchain_agent = agent.langchain_agent.bind(**options)
                try:
                    agent.reply("demo_user", "learn", introduction)
                    answer = agent.reply("demo_user", "fresh", question)["response"]
                except Exception as exc:
                    detail = str(exc)
                    api_key = os.getenv("OPENAI_API_KEY")
                    if api_key:
                        detail = detail.replace(api_key, "[REDACTED]")
                    frames = traceback.extract_tb(exc.__traceback__)[-6:]
                    where = " > ".join(f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}" for frame in frames)
                    raise SystemExit(f"Live demo failed: {type(exc).__name__}: {detail} [{where}]") from None
                threads = ("learn", "fresh")
                token_count = sum(agent.token_usage(thread) for thread in threads)
                prompt_count = sum(agent.prompt_token_usage(thread) for thread in threads)
                clean_answer = answer.replace("\n", " ").replace("|", "/")
                print(
                    f"| {agent_name} | {mode} | {recall_points(answer, expected):.2f} | "
                    f"{token_count} | {prompt_count} | {agent.memory_file_size('demo_user')} | {clean_answer} |"
                )


if __name__ == "__main__":
    main()
