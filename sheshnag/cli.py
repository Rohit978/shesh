from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .engine import GenerationOptions, LocalTextGenerator
from .errors import SheshError
from .registry import (
    ModelRecord,
    cache_dir,
    get_model,
    infer_alias,
    infer_backend,
    load_registry,
    save_registry,
)


BACKENDS = ("auto", "transformer", "mamba")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shesh",
        description="Run local Mamba and Transformer language models from an Ollama-like CLI.",
    )
    parser.add_argument("--version", action="store_true", help="Print the CLI version and exit.")
    subparsers = parser.add_subparsers(dest="command")

    pull = subparsers.add_parser("pull", help="Download or register a model.")
    pull.add_argument("source", help="Hugging Face repo id or local model directory.")
    pull.add_argument("--alias", help="Local name for the model.")
    pull.add_argument("--backend", choices=BACKENDS, default="auto", help="Runtime backend hint.")
    pull.add_argument("--revision", help="Hugging Face revision, branch, or commit.")
    pull.add_argument("--trust-remote-code", action="store_true", help="Allow custom model code from the model repo.")
    group = pull.add_mutually_exclusive_group()
    group.add_argument("--4bit", action="store_true", help="Load the model in 4-bit precision (requires bitsandbytes).")
    group.add_argument("--8bit", action="store_true", help="Load the model in 8-bit precision (requires bitsandbytes).")
    pull.set_defaults(func=cmd_pull)

    create = subparsers.add_parser("create", help="Create a model from a Modelfile.")
    create.add_argument("alias", help="Name of the new model to create.")
    create.add_argument("-f", "--file", default="Modelfile", help="Name of the Modelfile (default 'Modelfile').")
    create.set_defaults(func=cmd_create)

    serve = subparsers.add_parser("serve", help="Start the shesh REST API daemon.")
    serve.add_argument("--host", default="127.0.0.1", help="Host IP to bind to.")
    serve.add_argument("--port", type=int, default=11434, help="Port to bind to (default 11434).")
    serve.set_defaults(func=cmd_serve)

    list_cmd = subparsers.add_parser("list", help="List registered models.")
    list_cmd.set_defaults(func=cmd_list)

    show = subparsers.add_parser("show", help="Show model metadata.")
    show.add_argument("alias")
    show.set_defaults(func=cmd_show)

    rm = subparsers.add_parser("rm", help="Remove a model from the local registry.")
    rm.add_argument("alias")
    rm.add_argument("--delete-files", action="store_true", help="Also delete cached model files managed by shesh.")
    rm.set_defaults(func=cmd_rm)

    run = subparsers.add_parser("run", help="Run one prompt against a model.")
    add_generation_args(run)
    run.add_argument("alias")
    run.add_argument("prompt", nargs="*", help="Prompt text. If omitted, stdin is used.")
    run.set_defaults(func=cmd_run)

    chat = subparsers.add_parser("chat", help="Start an interactive chat session.")
    add_generation_args(chat)
    chat.add_argument("alias")
    chat.set_defaults(func=cmd_chat)

    return parser


def add_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, mps, or another torch device string.")
    parser.add_argument("--dtype", default="auto", help="auto, fp16, bf16, or fp32.")


def cmd_pull(args: argparse.Namespace) -> int:
    source_path = Path(args.source).expanduser()
    alias = args.alias or infer_alias(args.source)
    backend = infer_backend(args.source) if args.backend == "auto" else args.backend

    if source_path.exists():
        model_path = source_path.resolve()
        source = str(model_path)
    else:
        model_path = download_hf_model(
            args.source,
            revision=args.revision,
            alias=alias,
        )
        source = args.source

    quantization = None
    if args.__dict__.get("4bit"):
        quantization = "4bit"
    elif args.__dict__.get("8bit"):
        quantization = "8bit"

    models = load_registry()
    models[alias] = ModelRecord.create(
        alias=alias,
        source=source,
        backend=backend,
        path=str(model_path),
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        quantization=quantization,
    )
    save_registry(models)
    print(f"registered {alias} ({backend}) -> {model_path}")
    return 0


def download_hf_model(source: str, *, revision: str | None, alias: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SheshError(
            "Missing Python package 'huggingface_hub'. Install runtime dependencies with "
            "`python -m pip install -e .`."
        ) from exc

    target = cache_dir() / alias
    target.parent.mkdir(parents=True, exist_ok=True)
    downloaded = snapshot_download(
        repo_id=source,
        revision=revision,
        local_dir=target,
        local_dir_use_symlinks=False,
    )
    return Path(downloaded).resolve()


def cmd_list(args: argparse.Namespace) -> int:
    models = load_registry()
    if not models:
        print("No models registered. Try `shesh pull state-spaces/mamba-130m-hf --alias mamba-130m`.")
        return 0

    rows = [["NAME", "BACKEND", "SOURCE"]]
    rows.extend([[record.alias, record.backend, record.source] for record in models.values()])
    print_table(rows)
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    record = get_model(args.alias)
    print(json.dumps(record.__dict__, indent=2))
    return 0


def cmd_rm(args: argparse.Namespace) -> int:
    models = load_registry()
    record = models.pop(args.alias, None)
    if record is None:
        raise SheshError(f"Unknown model alias '{args.alias}'.")

    if args.delete_files:
        delete_managed_model_dir(Path(record.path))

    save_registry(models)
    print(f"removed {args.alias}")
    return 0


def delete_managed_model_dir(path: Path) -> None:
    resolved = path.expanduser().resolve()
    managed_root = cache_dir().resolve()
    if resolved == managed_root or managed_root not in resolved.parents:
        raise SheshError(f"Refusing to delete unmanaged path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def cmd_run(args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        prompt = sys.stdin.read().strip()
    if not prompt:
        raise SheshError("No prompt provided.")

    import json
    import urllib.request
    import urllib.error

    options = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "device": args.device,
        "dtype": args.dtype,
    }

    url = "http://127.0.0.1:11434/api/generate"
    data = json.dumps({"model": args.alias, "prompt": prompt, "options": options}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    
    try:
        response = urllib.request.urlopen(req)
        for chunk in response:
            print(chunk.decode("utf-8"), end="", flush=True)
        print()
        return 0
    except urllib.error.URLError:
        pass # Fallback to local loading
        
    generator = create_generator(args)
    prompt = generator.format_chat([], prompt)
    for chunk in generator.stream(prompt):
        print(chunk, end="", flush=True)
    print()
    return 0

def cmd_create(args: argparse.Namespace) -> int:
    modelfile_path = Path(args.file)
    if not modelfile_path.exists():
        raise SheshError(f"Modelfile not found: {args.file}")
    
    content = modelfile_path.read_text(encoding="utf-8")
    lines = content.splitlines()
    
    base_alias = None
    system_prompt = None
    parameters = {}
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(" ", 1)
        if len(parts) < 2:
            continue
        cmd = parts[0].upper()
        arg = parts[1].strip()
        
        if cmd == "FROM":
            base_alias = arg
        elif cmd == "SYSTEM":
            if arg.startswith('"') and arg.endswith('"'):
                arg = arg[1:-1]
            system_prompt = arg
        elif cmd == "PARAMETER":
            param_parts = arg.split(" ", 1)
            if len(param_parts) == 2:
                param_name, param_value = param_parts
                try:
                    parameters[param_name] = float(param_value) if "." in param_value else int(param_value)
                except ValueError:
                    parameters[param_name] = param_value

    if not base_alias:
        raise SheshError("Modelfile must contain a 'FROM <base_alias>' instruction.")
        
    base_record = get_model(base_alias)
    
    models = load_registry()
    models[args.alias] = ModelRecord.create(
        alias=args.alias,
        source=base_record.source,
        backend=base_record.backend,
        path=base_record.path,
        revision=base_record.revision,
        trust_remote_code=base_record.trust_remote_code,
        system_prompt=system_prompt,
        parameters=parameters,
        base_alias=base_alias,
        quantization=base_record.quantization,
    )
    save_registry(models)
    print(f"Created model {args.alias} from {base_alias}")
    return 0

def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        raise SheshError("API dependencies not installed. Run `pip install -e .[api]`")
    
    print(f"Starting Shesh REST API on {args.host}:{args.port}")
    uvicorn.run("sheshnag.server:app", host=args.host, port=args.port, log_level="info")
    return 0


ORANGE_L = '\033[38;5;214m'
ORANGE_D = '\033[38;5;202m'
RESET = '\033[0m'

BANNER = (
    "\n"
    f"{ORANGE_L}███████╗██╗  ██╗███████╗███████╗██╗  ██╗███╗   ██╗ █████╗  ██████╗ {RESET}\n"
    f"{ORANGE_L}██╔════╝██║  ██║██╔════╝██╔════╝██║  ██║████╗  ██║██╔══██╗██╔════╝ {RESET}\n"
    f"{ORANGE_L}███████╗███████║█████╗  ███████╗███████║██╔██╗ ██║███████║██║  ███╗{RESET}\n"
    f"{ORANGE_D}╚════██║██╔══██║██╔══╝  ╚════██║██╔══██║██║╚██╗██║██╔══██║██║   ██║{RESET}\n"
    f"{ORANGE_D}███████║██║  ██║███████╗███████║██║  ██║██║ ╚████║██║  ██║╚██████╔╝{RESET}\n"
    f"{ORANGE_D}╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝ ╚═════╝ {RESET}\n"
    "\n"
)


def cmd_chat(args: argparse.Namespace) -> int:
    import os
    if sys.platform == "win32":
        os.system("")
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

    print(BANNER, flush=True)
    print("Interactive chat. Type /exit or press Ctrl+C to quit.\n", flush=True)
    import json
    import urllib.request
    import urllib.error

    options = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "device": args.device,
        "dtype": args.dtype,
    }

    # Test if API is alive
    api_alive = False
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1)
        api_alive = True
    except urllib.error.URLError:
        pass

    if not api_alive:
        print(f"Loading model '{args.alias}' into memory... (this may take a few seconds on first run)\n", flush=True)
        generator = create_generator(args)
    
    transcript: list[tuple[str, str]] = []

    while True:
        try:
            user_text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if user_text in {"/exit", "/quit"}:
            return 0
        if not user_text:
            continue

        print("", end="", flush=True)
        chunks: list[str] = []

        if api_alive:
            messages = []
            for user_msg, asst_msg in transcript:
                messages.append({"role": "user", "content": user_msg})
                messages.append({"role": "assistant", "content": asst_msg})
            messages.append({"role": "user", "content": user_text})
            
            url = "http://127.0.0.1:11434/api/chat"
            data = json.dumps({"model": args.alias, "messages": messages, "options": options}).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            try:
                response = urllib.request.urlopen(req)
                for chunk in response:
                    text = chunk.decode("utf-8")
                    chunks.append(text)
                    print(text, end="", flush=True)
            except urllib.error.URLError as e:
                print(f"\nAPI Error: {e}")
                return 1
        else:
            prompt = generator.format_chat(transcript, user_text)
            for chunk in generator.stream(prompt):
                chunks.append(chunk)
                print(chunk, end="", flush=True)
        
        print()
        transcript.append((user_text, "".join(chunks).strip()))


def create_generator(args: argparse.Namespace) -> LocalTextGenerator:
    record = get_model(args.alias)
    options = GenerationOptions(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device=args.device,
        dtype=args.dtype,
    )
    return LocalTextGenerator(record, options)




def print_table(rows: list[list[str]]) -> None:
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    for row_index, row in enumerate(rows):
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))
        if row_index == 0:
            print("  ".join("-" * width for width in widths))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        from . import __version__

        print(__version__)
        return 0
    if not hasattr(args, "func"):
        parser.print_help()
        return 0

    try:
        return args.func(args)
    except SheshError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
