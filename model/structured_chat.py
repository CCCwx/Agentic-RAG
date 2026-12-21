"""LangChain interface shared by subprocess and HTTP chat backends."""
from abc import abstractmethod

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel


class StructuredChat(Runnable):
    @abstractmethod
    def _complete(self, prompt, schema: type[BaseModel] | None = None, *, images: tuple[bytes, ...] = ()) -> str:
        ...

    def invoke(self, input, config=None, **kwargs) -> AIMessage:
        return AIMessage(content=self._complete(input))

    def with_structured_output(self, schema: type[BaseModel], *, images: tuple[bytes, ...] = ()):
        def parse(prompt):
            raw = self._complete(prompt, schema, images=images) if images else self._complete(prompt, schema)
            return schema.model_validate_json(raw)
        return RunnableLambda(parse)
