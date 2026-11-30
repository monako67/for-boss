"""FastAPI: liveness, readiness и stateless API существующего CareerBot."""
import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
import config
from bot import CareerBot
from corpus_hash import verified_vectors

logger = logging.getLogger(__name__)


class Message(BaseModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=10000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"message": "Какие навыки нужны Python-разработчику?", "mode": "rag", "history": []}]})
    message: str = Field(min_length=1, max_length=4000)
    mode: Literal['rag', 'agent'] = 'rag'
    history: list[Message] = Field(default_factory=list, max_length=20)

    @field_validator('message')
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError('Message must not be blank')
        return value.strip()

    @field_validator('history')
    @classmethod
    def alternating(cls, value):
        if len(value) % 2 or any(item.role != ('user' if i % 2 == 0 else 'assistant')
                                 for i, item in enumerate(value)):
            raise ValueError('History must contain user/assistant pairs')
        return value


class ChatResponse(BaseModel):
    answer: str
    history: list[Message]


class RequestBot(CareerBot):
    def _load_history(self):
        return []

    def _save_history(self):
        pass  # History belongs to the request, never to a shared file.


def warm_model():
    from rag.embedder import get_model
    model = get_model()
    if len(model.encode('готовность')) != 384:
        raise ValueError('Embedding dimensions mismatch')
    # Agent compatibility must use exactly the same cached model.
    import rag.compat
    rag.compat._model = model


def create_app(model_loader=warm_model):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model_ready = False
        try:
            model_loader()
            app.state.model_ready = True
        except Exception as exc:
            logger.error('Model initialization failed: %s', type(exc).__name__)
        yield
        app.state.model_ready = False

    app = FastAPI(title='Career Advisor API', version='1.0.0', lifespan=lifespan)
    lock = threading.Lock()

    def load_ready():
        try:
            if not getattr(app.state, 'model_ready', False):
                raise ValueError('Model not ready')
            return verified_vectors()[0]
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(503, 'Index/model unavailable or stale') from None

    @app.get('/healthz', response_class=PlainTextResponse)
    def healthz():
        return 'OK'

    @app.get('/readyz', response_class=PlainTextResponse)
    def readyz():
        load_ready()
        return 'READY'

    @app.post('/chat', response_model=ChatResponse)
    def chat(request: ChatRequest):
        records = load_ready()
        bot = RequestBot()
        bot.vectors = records
        bot.history = [item.model_dump() for item in request.history]
        try:
            # One model and GigaChat client per replica; serialize their use.
            with lock:
                answer = bot.answer(request.message, request.mode)
        except RuntimeError:
            logger.error('Chat dependency unavailable')
            raise HTTPException(503, 'Chat provider unavailable; check server configuration') from None
        except Exception as exc:
            logger.error('Chat failed: %s', type(exc).__name__)
            raise HTTPException(502, 'Chat processing failed') from None
        return ChatResponse(answer=answer, history=bot.history[-20:])

    return app


app = create_app()


def start_health_server():
    """Совместимость с консольным main.py; Docker запускает Uvicorn напрямую."""
    import os
    import uvicorn
    threading.Thread(target=uvicorn.run, args=(app,),
                     kwargs={'host':'0.0.0.0','port':int(os.getenv('HEALTH_PORT','8000'))},
                     daemon=True).start()
