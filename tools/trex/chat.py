"""
Minimal terminal chat for a T-REX model (text + optional image input via the embedded vision tower).

Usage:
  python tools/trex/chat.py -m <model.trex or its directory> [--temp 0.7] [--max-tokens 1024]
  python tools/trex/chat.py -m <model.trex> --image photo.png --prompt "Describe this image."
Type '/image path/to/img.png your question' during chat, or an empty line / Ctrl+C to quit.
"""
import argparse
import pathlib
import re
import sys

FORK = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FORK))
sys.path.insert(0, str(FORK / "examples"))

from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job, ComboSampler, GreedySampler
from chat_templates import prompt_formats


def encode_images(config, tokenizer, paths: list) -> list:
    """Loads the vision tower just long enough to encode the images"""
    from PIL import Image
    images = [Image.open(path).convert("RGB") for path in paths]
    # The text model's expert cache holds most of the free VRAM
    config.stc.release_expert_cache()
    vision_model = Model.from_config(config, component = "vision")
    vision_model.load()
    try:
        return [vision_model.get_image_embeddings(tokenizer, image) for image in images]
    finally:
        vision_model.unload()


def main():
    ap = argparse.ArgumentParser(description = "Chat with a T-REX model")
    ap.add_argument("-m", "--model", required = True, help = ".trex file, or the directory holding it")
    ap.add_argument("-cs", "--cache-size", type = int, default = 8192, help = "context length in tokens")
    ap.add_argument("--max-tokens", type = int, default = 1024, help = "longest reply")
    ap.add_argument("--temp", type = float, default = 0.7, help = "0 = greedy")
    ap.add_argument("--system", type = str, default = None, help = "system prompt")
    ap.add_argument("--image", action = "append", default = [], help = "image path for the first/single turn (repeatable)")
    ap.add_argument("--prompt", type = str, default = None, help = "single-shot prompt (non-interactive)")
    ap.add_argument("--no-vision", action = "store_true", help = "skip loading the vision tower")
    args = ap.parse_args()
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding = "utf-8", errors = "replace")

    config = Config.from_directory(args.model)
    has_vision = not args.no_vision and "vision" in config.model_classes
    if args.image and not has_vision:
        raise SystemExit("Image input is off, or this .trex file has no vision tower.")
    tokenizer = Tokenizer.from_config(config)
    cli_embeddings = encode_images(config, tokenizer, args.image) if args.image else []

    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens = args.cache_size)
    model.load(progressbar = True)
    generator = Generator(model = model, cache = cache, tokenizer = tokenizer, max_batch_size = 1)

    template = prompt_formats["mistral3"]("User", "Assistant")
    system = args.system or template.default_system_prompt(False)
    stop = template.stop_conditions(tokenizer)
    history = []
    all_embeddings = []

    def run_turn(user_text: str, turn_embeddings: list):
        if turn_embeddings:
            prefix = "".join(e.text_alias for e in turn_embeddings)
            user_text = prefix + ("\n" + user_text if user_text else "")
            all_embeddings.extend(turn_embeddings)
        history.append((user_text, None))
        while True:
            text = template.format(system, history, False)
            ids = tokenizer.encode(
                text,
                add_bos = template.add_bos(),
                encode_special_tokens = True,
                embeddings = all_embeddings or None,
            )
            if ids.shape[-1] + args.max_tokens <= args.cache_size or len(history) == 1:
                break
            history.pop(0)  # drop the oldest turn to make room
        room = args.cache_size - ids.shape[-1]
        if room < 1:
            print("That message doesn't fit in the cache, raise --cache-size.")
            history.pop()
            return

        sampler = GreedySampler() if args.temp <= 0 else ComboSampler(temperature = args.temp)
        job = Job(
            input_ids = ids,
            max_new_tokens = min(args.max_tokens, room),
            sampler = sampler,
            stop_conditions = stop,
            embeddings = all_embeddings or None,
        )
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
        history[-1] = (user_text, reply.strip())

    if args.prompt is not None:
        run_turn(args.prompt, cli_embeddings)
        return

    if cli_embeddings:
        run_turn("Describe this image.", cli_embeddings)

    while True:
        try:
            line = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        turn_embs = []
        if line.startswith("/image "):
            if not has_vision:
                print("Image input is off, or this .trex file has no vision tower.")
                continue
            # The path may be quoted, for names with spaces
            match = re.match(r'(?:"([^"]+)"|(\S+))\s*(.*)', line[len("/image "):].strip())
            img_path = match and (match[1] or match[2])
            if not img_path or not pathlib.Path(img_path).is_file():
                print(f"No such file: {img_path}")
                continue
            line = match[3] or "Describe this image."
            turn_embs = encode_images(config, tokenizer, [img_path])
        run_turn(line, turn_embs)


if __name__ == "__main__":
    main()
