import time
import threading
from enum import Enum, auto
from typing import Callable, Dict, List

from core.logger import get_logger


class AssistantState(Enum):
    SLEEPING = auto()
    LISTENING = auto()
    PROCESSING = auto()
    ERROR = auto()


StateCallback = Callable[[AssistantState, AssistantState], None]


class StateMachine:
    def __init__(self, idle_timeout: float = 15.0):
        self._state = AssistantState.SLEEPING
        self._idle_timeout = idle_timeout
        self._last_activity = time.time()

        self._lock = threading.Lock()
        self.logger = get_logger("state")

        self._transitions: Dict[AssistantState, List[AssistantState]] = {
            AssistantState.SLEEPING: [AssistantState.LISTENING],
            AssistantState.LISTENING: [AssistantState.PROCESSING, AssistantState.SLEEPING],
            AssistantState.PROCESSING: [AssistantState.LISTENING, AssistantState.SLEEPING],
            AssistantState.ERROR: [AssistantState.SLEEPING, AssistantState.LISTENING],
        }

        self._callbacks: Dict[AssistantState, List[StateCallback]] = {
            state: [] for state in AssistantState
        }

    @property
    def state(self) -> AssistantState:
        return self._state

    def on_state_change(self, state: AssistantState, callback: StateCallback):
        self._callbacks[state].append(callback)

    def transition_to(self, new_state: AssistantState) -> bool:
        with self._lock:
            if new_state not in self._transitions.get(self._state, []):
                self.logger.warning(
                    f"Invalid transition: {self._state.name} → {new_state.name}"
                )
                return False

            old_state = self._state
            self._state = new_state
            self._last_activity = time.time()

            self.logger.info(f"STATE: {old_state.name} → {new_state.name}")

        # callbacks OUTSIDE lock (important)
        for cb in self._callbacks.get(new_state, []):
            try:
                cb(old_state, new_state)
            except Exception as e:
                self.logger.error(f"Callback error: {e}")

        return True

    # --- High-level APIs (cleaner usage) ---

    def wake_up(self):
        return self.transition_to(AssistantState.LISTENING)

    def start_processing(self):
        return self.transition_to(AssistantState.PROCESSING)

    def finish_processing(self):
        return self.transition_to(AssistantState.LISTENING)

    def sleep(self):
        return self.transition_to(AssistantState.SLEEPING)

    def error(self):
        return self.transition_to(AssistantState.ERROR)

    # --- Activity tracking ---

    def update_activity(self):
        self._last_activity = time.time()

    def check_idle_timeout(self):
        if self._state == AssistantState.LISTENING:
            if time.time() - self._last_activity > self._idle_timeout:
                self.logger.info("Idle timeout reached → sleeping")
                return self.sleep()
        return False

    def __str__(self):
        return f"StateMachine(state={self._state.name})"