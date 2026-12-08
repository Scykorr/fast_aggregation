"""Обработчик цикла asyncio на Windows.

Обрыв сокета со стороны узла даёт ConnectionResetError внутри Proactor.
Это не падение координатора: запрос уже завершился ошибкой HTTP.
"""

from __future__ import annotations


def quiet_connection_reset(loop, context: dict) -> None:
    exc = context.get("exception")
    if isinstance(exc, ConnectionResetError):
        return
    previous = getattr(loop, "_fastagg_previous_handler", None)
    if previous is not None:
        previous(loop, context)
        return
    loop.default_exception_handler(context)


def install_quiet_reset(loop) -> None:
    current = loop.get_exception_handler()
    if current is not quiet_connection_reset:
        loop._fastagg_previous_handler = current
    loop.set_exception_handler(quiet_connection_reset)
