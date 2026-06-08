from __future__ import annotations

from dataclasses import dataclass
from threading import Thread
from typing import Iterator

from .errors import SheshError
from .registry import ModelRecord


@dataclass(frozen=True)
class GenerationOptions:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    device: str = "auto"
    dtype: str = "auto"


class LocalTextGenerator:
    def __init__(self, record: ModelRecord, options: GenerationOptions) -> None:
        self.record = record
        self.options = options
        self._mode = "hf"
        self._torch = _import_required("torch", "Install runtime dependencies with `python -m pip install -e .`.")
        transformers = _import_required(
            "transformers",
            "Install runtime dependencies with `python -m pip install -e .`.",
        )
        transformers.logging.set_verbosity_error()
        transformers.utils.logging.disable_progress_bar()
        self._streamer_cls = transformers.TextIteratorStreamer
        self._tokenizer = None
        self._model = None

        try:
            self._load_hf(transformers)
        except Exception as exc:
            if record.backend != "mamba":
                raise
            self._load_native_mamba(transformers, exc)

        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    def _load_hf(self, transformers) -> None:
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.record.path,
            trust_remote_code=self.record.trust_remote_code,
        )
        self._model = self._load_hf_model(transformers)
        self._mode = "hf"

    def _load_hf_model(self, transformers):
        dtype = self._resolve_dtype()
        device = self._resolve_device()
        kwargs = {
            "trust_remote_code": self.record.trust_remote_code,
            "dtype": dtype,
        }

        quant = getattr(self.record, "quantization", None)
        if quant == "4bit":
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(load_in_4bit=True)
        elif quant == "8bit":
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(load_in_8bit=True)

        if device == "auto" and not quant:
            kwargs["device_map"] = "auto"

        try:
            model = transformers.AutoModelForCausalLM.from_pretrained(self.record.path, **kwargs)
        except Exception as exc:
            hint = ""
            if self.record.backend == "mamba":
                hint = (
                    " For native Mamba checkpoints, install the mamba extras and prefer Hugging Face "
                    "`*-hf` checkpoints when available."
                )
            raise SheshError(f"Could not load model '{self.record.alias}'.{hint} Details: {exc}") from exc

        if device != "auto":
            model.to(device)
        model.eval()
        return model

    def _load_native_mamba(self, transformers, hf_error: Exception) -> None:
        try:
            from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        except ImportError as exc:
            raise SheshError(
                "Could not load this model through transformers, and native Mamba support is not installed. "
                "Install it with `python -m pip install -e .[mamba]`. "
                f"Transformers error: {hf_error}"
            ) from exc

        self._tokenizer = self._load_native_mamba_tokenizer(transformers)
        device = self._resolve_device()
        dtype = self._resolve_dtype()
        try:
            self._model = MambaLMHeadModel.from_pretrained(self.record.path, device=device, dtype=dtype)
        except Exception as exc:
            raise SheshError(f"Could not load native Mamba model '{self.record.alias}'. Details: {exc}") from exc
        self._model.eval()
        self._mode = "native_mamba"

    def _load_native_mamba_tokenizer(self, transformers):
        try:
            return transformers.AutoTokenizer.from_pretrained(
                self.record.path,
                trust_remote_code=self.record.trust_remote_code,
            )
        except Exception:
            return transformers.AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")

    def _resolve_device(self) -> str:
        requested = self.options.device
        if requested != "auto":
            return requested

        torch = self._torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self):
        torch = self._torch
        requested = self.options.dtype
        if requested == "auto":
            device = self._resolve_device()
            return torch.float16 if device in {"auto", "cuda", "mps"} else torch.float32
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        try:
            return mapping[requested.lower()]
        except KeyError as exc:
            raise SheshError(f"Unsupported dtype '{requested}'. Use auto, fp16, bf16, or fp32.") from exc

    def format_chat(self, transcript: list[tuple[str, str]], user_text: str) -> str:
        messages = []
        if getattr(self.record, "system_prompt", None):
            messages.append({"role": "system", "content": self.record.system_prompt})
        for user_msg, asst_msg in transcript:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": asst_msg})
        messages.append({"role": "user", "content": user_text})

        try:
            return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = ""
            if getattr(self.record, "system_prompt", None):
                text += f"{self.record.system_prompt}\n\n"
            for user_msg, asst_msg in transcript:
                text += f"User: {user_msg}\nAssistant: {asst_msg}\n"
            text += f"User: {user_text}\nAssistant:"
            return text

    def stream(self, prompt: str) -> Iterator[str]:
        if self._mode == "native_mamba":
            yield self._generate_native_mamba(prompt)
            return

        tokenizer = self._tokenizer
        inputs = tokenizer(prompt, return_tensors="pt")
        model_device = next(self._model.parameters()).device
        inputs = {key: value.to(model_device) for key, value in inputs.items()}

        streamer = self._streamer_cls(tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": self.options.max_new_tokens,
            "do_sample": self.options.temperature > 0,
            "temperature": max(self.options.temperature, 1e-5),
            "top_p": self.options.top_p,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }

        thread = Thread(target=self._model.generate, kwargs=generation_kwargs, daemon=True)
        thread.start()
        for text in streamer:
            yield text
        thread.join()

    def _generate_native_mamba(self, prompt: str) -> str:
        tokenizer = self._tokenizer
        torch = self._torch
        inputs = tokenizer(prompt, return_tensors="pt")
        model_device = next(self._model.parameters()).device
        input_ids = inputs["input_ids"].to(model_device)
        max_length = input_ids.shape[-1] + self.options.max_new_tokens

        with torch.no_grad():
            output = self._model.generate(
                input_ids=input_ids,
                max_length=max_length,
                temperature=max(self.options.temperature, 1e-5),
                top_p=self.options.top_p,
                top_k=0,
                eos_token_id=tokenizer.eos_token_id,
            )

        sequences = getattr(output, "sequences", output)
        if isinstance(sequences, tuple):
            sequences = sequences[0]
        generated = sequences[0][input_ids.shape[-1] :]
        return tokenizer.decode(generated, skip_special_tokens=True)


def _import_required(module_name: str, hint: str):
    try:
        return __import__(module_name)
    except ImportError as exc:
        raise SheshError(f"Missing Python package '{module_name}'. {hint}") from exc
