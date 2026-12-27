"""Cancellable WebSocket sessions with a single resident model."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from threading import Event
from time import perf_counter
from typing import Literal
from uuid import uuid4

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError

from .adapters import CHECKPOINTS
from .hardware import memory_usage, preferred_model
from .model import DecodeState, POOL

log = logging.getLogger("uvicorn.error")
CLIENT_LIMIT = asyncio.Semaphore(2)
VERSION = 1


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=16000)


class Generation(BaseModel):
    prompt: str = Field(max_length=16000)
    history: list[Turn] = Field(default_factory=list, max_length=24)
    limit: int = Field(default=16, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.05, le=4)
    top_k: int = Field(default=40, ge=0, le=151936)
    top_p: float = Field(default=0.95, gt=0, le=1)
    repetition_penalty: float = Field(default=1, ge=1, le=2)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    greedy: bool = False
    concise: bool = False


async def warm_model():
    key = preferred_model()
    try:
        return await asyncio.to_thread(POOL.inspect, key)
    except Exception:
        if key == "gpt2":
            raise
        log.exception("Qwen startup failed; falling back to the GPT-2 checkpoint")
        return await asyncio.to_thread(POOL.inspect, "gpt2")


@asynccontextmanager
async def lifespan(app):
    app.state.loading = asyncio.create_task(warm_model())
    yield
    app.state.loading.cancel()
    with suppress(Exception, asyncio.CancelledError):
        await app.state.loading


app = FastAPI(title="SYNAPSE V2", version="2.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    task = app.state.loading
    if not task.done():
        return {"status": "loading"}
    try:
        resident = POOL.model
        metadata = resident.metadata() if resident is not None else task.result()
        return {"status": "ready", **metadata}
    except Exception as error:
        return {"status": "error", "message": str(error)}


@app.websocket("/ws")
async def observe(socket: WebSocket):
    await socket.accept()
    session = uuid4().hex
    sequence = 0
    send_lock = asyncio.Lock()
    cancelled = Event()
    disconnected = Event()
    generation_task = None
    active_id = None
    selected_key = None

    async def send(event, data=None, *, generation=None, step=None):
        if disconnected.is_set():
            return
        nonlocal sequence
        async with send_lock:
            sequence += 1
            envelope = {"v": VERSION, "event": event, "session": session, "sequence": sequence,
                        "generation": generation, "step": step,
                        "timestamp": datetime.now(timezone.utc).isoformat(), "data": data}
            await asyncio.wait_for(socket.send_json(envelope), timeout=12)

    async def load(key=None):
        nonlocal selected_key
        await send("model_loading", {"key": key})
        try:
            if key:
                metadata = await asyncio.to_thread(POOL.inspect, key, disconnected)
            else:
                metadata = await asyncio.shield(socket.app.state.loading)
                resident = POOL.model
                if resident is None or resident.key != metadata["key"]:
                    metadata = await asyncio.to_thread(POOL.inspect, metadata["key"], disconnected)
            if metadata:
                selected_key = metadata["key"]
                await send("model_ready", metadata)
        except (WebSocketDisconnect, TimeoutError):
            disconnected.set()
        except Exception as error:
            selected_key = None
            await send("error", {"scope": "model", "message": str(error)})

    async def generate(key, settings, generation):
        count = 0
        acquired = None
        start = perf_counter()
        try:
            async with CLIENT_LIMIT:
                try:
                    acquired = await asyncio.to_thread(POOL.acquire, key, cancelled)
                    if acquired is not None and not cancelled.is_set():
                        model = acquired
                        history = [item.model_dump() for item in settings.history]
                        ids = await asyncio.to_thread(model.tokenize, settings.prompt, settings.limit, history, settings.concise)
                        await send("generation_started", {"key": key}, generation=generation)
                        await send("tokens_created", [model.token(i) for i in ids], generation=generation)
                        prompt_tokens = await asyncio.to_thread(model.prompt_tokens, settings.prompt, ids)
                        await send("prompt_tokens", prompt_tokens, generation=generation)
                        rng = torch.Generator().manual_seed(settings.seed)
                        embedding_token = next((token for token in reversed(prompt_tokens)
                                                if any(char.isalnum() for char in token["text"])), None)
                        state = DecodeState(compact=True,
                                            prompt_position=embedding_token["position"] if embedding_token else None)
                        start = perf_counter()
                        for step in range(settings.limit):
                            if cancelled.is_set():
                                break
                            snapshot = await asyncio.to_thread(model.step, ids, state, settings, rng, cancelled)
                            if cancelled.is_set() or snapshot is None:
                                break
                            count += 1
                            snapshot["tokensPerSecond"] = count / max(perf_counter() - start, 0.001)
                            snapshot["memory"] = memory_usage(model.device)
                            await send("token_step", snapshot, generation=generation, step=step)
                            ids.append(snapshot["selected"]["id"])
                            if snapshot["done"]:
                                break
                        state.cache = None
                finally:
                    if acquired is not None:
                        acquired = None
                        model = None
                        POOL.release()
            await send("generation_cancelled" if cancelled.is_set() else "generation_completed",
                       {"count": count}, generation=generation)
        except (WebSocketDisconnect, TimeoutError):
            disconnected.set()
            cancelled.set()
        except Exception as error:
            if not isinstance(error, ValueError):
                log.exception("Generation failed")
            await send("error", {"scope": "generation", "message": str(error)}, generation=generation)

    load_task = asyncio.create_task(load())
    try:
        while not disconnected.is_set():
            try:
                command = await socket.receive_json()
            except ValueError:
                await send("error", {"scope": "command", "message": "Expected a JSON command."})
                continue
            if not isinstance(command, dict):
                await send("error", {"scope": "command", "message": "Expected a command object."})
                continue
            action = command.get("action")
            if action == "cancel":
                if command.get("generation") == active_id:
                    cancelled.set()
                continue
            busy = bool(generation_task and not generation_task.done())
            if action == "select_model":
                key = command.get("model")
                if not isinstance(key, str) or key not in CHECKPOINTS or busy or not load_task.done():
                    await send("error", {"scope": "switch", "message": "Stop generation before changing checkpoints."})
                else:
                    load_task = asyncio.create_task(load(key))
                continue
            requested = command.get("generation")
            if not isinstance(requested, str) or not 1 <= len(requested) <= 64:
                await send("error", {"scope": "command", "message": "Invalid generation identifier."})
                continue
            if action != "generate" or not load_task.done() or selected_key is None:
                await send("error", {"scope": "command", "message": "Model unavailable or unknown command."},
                           generation=requested)
                continue
            if busy:
                await send("error", {"scope": "command", "message": "A generation is already in progress."},
                           generation=requested)
                continue
            if command.get("model", selected_key) != selected_key:
                await send("error", {"scope": "command", "message": "Wait for the requested model to load."},
                           generation=requested)
                continue
            try:
                settings = Generation.model_validate(command.get("settings"))
            except ValidationError as error:
                await send("error", {"scope": "command", "message": error.errors()[0]["msg"]},
                           generation=requested)
                continue
            active_id = requested
            cancelled.clear()
            generation_task = asyncio.create_task(generate(selected_key, settings, requested))
    except (WebSocketDisconnect, TimeoutError):
        pass
    finally:
        disconnected.set()
        cancelled.set()
        for task in (load_task, generation_task):
            if task:
                with suppress(Exception, asyncio.CancelledError):
                    await task
