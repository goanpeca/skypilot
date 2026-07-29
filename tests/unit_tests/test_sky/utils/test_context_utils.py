"""Unit tests for sky.utils.context_utils module."""
import asyncio
import threading
import time
from typing import Optional, Union

import pytest

from sky.utils import context
from sky.utils import context_utils


@context_utils.cancellation_guard
def original_function(arg1: int, arg2: str) -> Optional[Union[int, str]]:
    return None


def _run_in_fresh_thread(func):
    """Run func in a new thread, which starts with no context set.

    Contextvars are per-thread, so a context initialized (and cancelled) inside
    func stays there: leaking a cancelled context into the test process would
    make cancellation_guard raise in every later test.
    """
    box = {}

    def target():
        try:
            box['value'] = func()
        except Exception as e:  # pylint: disable=broad-except
            box['error'] = e

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    if 'error' in box:
        raise box['error']
    return box.get('value')


def test_cancellation_guard_perserves_typecheck():
    # Verify that the decorated function has the same signature
    assert original_function.__name__ == 'original_function'
    assert original_function.__annotations__ == {
        'arg1': int,
        'arg2': str,
        'return': Optional[Union[int, str]]
    }

    # Verify that the decorated function can be called with the same signature
    assert original_function(1, 'test') is None


def test_cancellable_sleep_without_context_sleeps():
    """Outside a context, it behaves like time.sleep()."""

    def body():
        assert context.get() is None
        start = time.time()
        context_utils.cancellable_sleep(0.2)
        return time.time() - start

    assert _run_in_fresh_thread(body) >= 0.2


def test_cancellable_sleep_raises_if_already_canceled():

    def body():
        context.initialize()
        ctx = context.get()
        assert ctx is not None
        ctx.cancel()
        with pytest.raises(asyncio.CancelledError):
            context_utils.cancellable_sleep(30)

    _run_in_fresh_thread(body)


def test_cancellable_sleep_returns_after_full_duration():

    def body():
        context.initialize()
        start = time.time()
        context_utils.cancellable_sleep(0.3, poll_interval=0.05)
        return time.time() - start

    assert _run_in_fresh_thread(body) >= 0.3


def test_cancellable_sleep_wakes_when_canceled_mid_sleep():
    """A long sleep gives the thread back shortly after cancel(), rather than
    at the end of the requested duration."""

    def body():
        context.initialize()
        ctx = context.get()
        assert ctx is not None
        threading.Timer(0.1, ctx.cancel).start()
        start = time.time()
        with pytest.raises(asyncio.CancelledError):
            context_utils.cancellable_sleep(60, poll_interval=0.05)
        return time.time() - start

    elapsed = _run_in_fresh_thread(body)
    assert elapsed < 5, f'cancellable_sleep held the thread for {elapsed}s'
