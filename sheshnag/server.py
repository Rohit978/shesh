import time
import threading
from typing import Dict, Any, List, Optional
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .registry import load_registry, get_model
from .engine import create_generator, GenerationOptions
from .cli import add_generation_args
import argparse

app = FastAPI(title="Sheshnag Local API")

class ModelManager:
    def __init__(self):
        self.current_generator = None
        self.current_alias = None
        self.last_used = 0.0
        self.keep_alive = 300  # 5 minutes
        self.lock = threading.Lock()
        
        # Start a background thread to unload models
        threading.Thread(target=self._janitor, daemon=True).start()

    def _janitor(self):
        while True:
            time.sleep(10)
            with self.lock:
                if self.current_generator and time.time() - self.last_used > self.keep_alive:
                    print(f"Unloading model {self.current_alias} due to inactivity.")
                    self.current_generator = None
                    self.current_alias = None
                    import gc
                    import torch
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    def get_generator(self, alias: str, params: dict):
        with self.lock:
            self.last_used = time.time()
            if self.current_alias == alias and self.current_generator:
                # Update options
                self.current_generator.options = GenerationOptions(**params)
                return self.current_generator
            
            print(f"Loading model {alias} into memory...")
            record = get_model(alias)
            options = GenerationOptions(**params)
            
            # This is a bit hacky to reuse the existing create_generator function which expects an argparse namespace
            class Args:
                pass
            args = Args()
            args.alias = alias
            args.max_new_tokens = options.max_new_tokens
            args.temperature = options.temperature
            args.top_p = options.top_p
            args.device = options.device
            args.dtype = options.dtype
            
            self.current_generator = create_generator(args)
            self.current_alias = alias
            return self.current_generator

manager = ModelManager()

class GenerateRequest(BaseModel):
    model: str
    prompt: str
    system: Optional[str] = None
    stream: bool = True
    options: dict = {}

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: List[Message]
    stream: bool = True
    options: dict = {}


@app.get("/api/tags")
def list_models():
    models = load_registry()
    response = []
    for alias, record in models.items():
        response.append({
            "name": alias,
            "modified_at": record.created_at,
            "size": 0, # Not currently tracked
            "digest": "",
            "details": {
                "format": record.backend,
                "family": record.backend,
                "quantization_level": getattr(record, "quantization", "") or ""
            }
        })
    return {"models": response}


@app.post("/api/generate")
def generate(req: GenerateRequest):
    try:
        generator = manager.get_generator(req.model, req.options)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
        
    prompt = req.prompt
    if req.system:
        # Override the registry system prompt for this request
        generator.record = get_model(req.model)
        object.__setattr__(generator.record, "system_prompt", req.system)
        
    formatted_prompt = generator.format_chat([], prompt)
    
    def generate_stream():
        for chunk in generator.stream(formatted_prompt):
            yield chunk

    if req.stream:
        return StreamingResponse(generate_stream(), media_type="text/plain")
    else:
        full_text = "".join(list(generate_stream()))
        return {"model": req.model, "response": full_text}


@app.post("/api/chat")
def chat(req: ChatRequest):
    try:
        generator = manager.get_generator(req.model, req.options)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
        
    # Convert messages to transcript format expected by format_chat
    # This is a basic conversion, for more complex roles (tool calls) engine.py format_chat needs update
    transcript = []
    user_msg = ""
    
    for msg in req.messages[:-1]:
        if msg.role == "user":
            user_msg = msg.content
        elif msg.role == "assistant":
            transcript.append((user_msg, msg.content))
            user_msg = ""
            
    last_msg = req.messages[-1].content if req.messages and req.messages[-1].role == "user" else ""
    formatted_prompt = generator.format_chat(transcript, last_msg)
    
    def chat_stream():
        for chunk in generator.stream(formatted_prompt):
            yield chunk

    if req.stream:
        return StreamingResponse(chat_stream(), media_type="text/plain")
    else:
        full_text = "".join(list(chat_stream()))
        return {"model": req.model, "message": {"role": "assistant", "content": full_text}}
