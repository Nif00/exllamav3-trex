"""
Minimal terminal chat for a T-REX model, without the extra packages examples/chat.py needs.

Usage: python tools/trex/chat.py -m <model.trex or its directory> [--temp 0.7] [--max-tokens 1024]
Type an empty line or Ctrl+C to quit.
"""
import argparse
import pathlib
import sys

FORK = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FORK))
sys.path.insert(0, str(FORK / "examples"))

from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job, ComboSampler, GreedySampler
from chat_templates import prompt_formats


def main():
    ap = argparse.ArgumentParser(description = "Chat with a T-REX model")
    ap.add_argument("-m", "--model", required = True, help = ".trex file, or the directory holding it")
    ap.add_argument("-cs", "--cache-size", type = int, default = 8192, help = "context length in tokens")
    ap.add_argument("--max-tokens", type = int, default = 1024, help = "longest reply")
    ap.add_argument("--temp", type = float, default = 0.7, help = "0 = greedy")
    ap.add_argument("--system", type = str, default = None, help = "system prompt")
    args = ap.parse_args()
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding = "utf-8", errors = "replace")

    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens = args.cache_size)
    model.load(progressbar = True)
    tokenizer = Tokenizer.from_config(config)
    generator = Generator(model = model, cache = cache, tokenizer = tokenizer, max_batch_size = 1)

    template = prompt_formats["mistral3"]("User", "Assistant")
    system = args.system or template.default_system_prompt(False)
    stop = template.stop_conditions(tokenizer)
    history = []

    while True:
        try:
            line = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break

        history.append((line, None))
        while True:
            text = template.format(system, history, False)
            ids = tokenizer.encode(text, add_bos = template.add_bos(), encode_special_tokens = True)
            if ids.shape[-1] + args.max_tokens <= args.cache_size or len(history) == 1:
                break
            history.pop(0)  # drop the oldest turn to make room
        room = args.cache_size - ids.shape[-1]
        if room < 1:
            print("That message doesn't fit in the cache, raise --cache-size.")
            history.pop()
            continue

        sampler = GreedySampler() if args.temp <= 0 else ComboSampler(temperature = args.temp)
        job = Job(input_ids = ids, max_new_tokens = min(args.max_tokens, room), sampler = sampler,
                  stop_conditions = stop)
        generator.enqueue(job)
        print("\nAssistant: ", end = "", flush = True)
        reply = ""
        try:
            while generator.num_remaining_jobs():
                for result in generator.iterate():
                    chunk = result.get("text", "")
                    reply += chunk
                    print(chunk, end = "", flush = True)
                    if result.get("eos") and result.get("time_generate"):
                        rate = result["new_tokens"] / result["time_generate"]
                        print(f"\n[{result['new_tokens']} tokens, {rate:.1f} tokens/s]")
        except KeyboardInterrupt:
            generator.cancel(job)
            print("\n[stopped]")
        history[-1] = (line, reply.strip())


if __name__ == "__main__":
    main()
