"""Pure-Python Voice-Controlled Snake engine, CommandGate, and controller."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from speech_kws.data.constants import SAMPLE_RATE
from speech_kws.demo.interfaces import (
    SNAKE_COMMANDS,
    CommandPrediction,
    CommandPredictor,
    _to_float_mono,
    compute_rms,
)

DIRECTION_VECTORS: dict[str, tuple[int, int]] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

DEFAULT_COLS = 22
DEFAULT_ROWS = 12
DEFAULT_TICK_MS = 185
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
DEFAULT_COOLDOWN_MS = 350.0
DEFAULT_VAD_RMS_THRESHOLD = 0.005


@dataclass
class SnakeState:
    """Snapshot of the Snake board and simulation state."""

    cols: int
    rows: int
    body: list[tuple[int, int]]
    direction: tuple[int, int]
    pending_direction: tuple[int, int]
    food: tuple[int, int] | None
    score: int
    running: bool
    game_over: bool
    won: bool
    status: str
    step_count: int


class SnakeGame:
    """22x12 Voice-Controlled Snake state machine matching web demo rules."""

    def __init__(
        self,
        cols: int = DEFAULT_COLS,
        rows: int = DEFAULT_ROWS,
        seed: int | None = 42,
    ) -> None:
        if cols < 4 or rows < 4:
            raise ValueError(f"Board must be at least 4x4, got {cols}x{rows}.")
        self.cols = int(cols)
        self.rows = int(rows)
        self._seed = seed
        self._rng = random.Random(seed)
        self.body: list[tuple[int, int]] = []
        self.direction: tuple[int, int] = (1, 0)
        self.pending_direction: tuple[int, int] = (1, 0)
        self.food: tuple[int, int] | None = None
        self.score = 0
        self.running = False
        self.game_over = False
        self.won = False
        self.status = "Paused"
        self.step_count = 0
        self.reset(seed=seed)

    @property
    def width(self) -> int:
        """Return board width in columns."""
        return self.cols

    @property
    def height(self) -> int:
        """Return board height in rows."""
        return self.rows

    @property
    def head(self) -> tuple[int, int]:
        """Return current (x, y) head coordinates."""
        return self.body[0]

    def _initial_body(self) -> list[tuple[int, int]]:
        if self.cols >= 7 and self.rows >= 7:
            return [(6, 6), (5, 6), (4, 6)]
        cx = max(2, self.cols // 2)
        cy = self.rows // 2
        return [(cx, cy), (cx - 1, cy), (cx - 2, cy)]

    def _spawn_food(self) -> tuple[int, int] | None:
        occupied = set(self.body)
        free_cells = [
            (x, y)
            for y in range(self.rows)
            for x in range(self.cols)
            if (x, y) not in occupied
        ]
        if not free_cells:
            return None
        return self._rng.choice(free_cells)

    def reset(self, seed: int | None = None) -> SnakeState:
        """Reset the Snake board to its initial paused state."""
        if seed is not None:
            self._seed = seed
            self._rng = random.Random(seed)
        elif self._seed is not None:
            self._rng = random.Random(self._seed)

        self.body = self._initial_body()
        self.direction = (1, 0)
        self.pending_direction = (1, 0)
        self.score = 0
        self.running = False
        self.game_over = False
        self.won = False
        self.status = "Paused"
        self.step_count = 0
        self.food = self._spawn_food()
        return self.snapshot()

    def apply_command(self, command: str | None) -> tuple[bool, str]:
        """Apply one of the 6 GSC v2 Snake commands to the game state.

        Args:
            command: Predicted command string (or ``None``).

        Returns:
            Tuple ``(applied, reason)`` describing whether the command modified
            game state and why.
        """
        cmd = command.strip().lower() if isinstance(command, str) else ""
        if cmd not in SNAKE_COMMANDS:
            return False, "non_command"

        if cmd == "stop":
            self.running = False
            if not self.game_over:
                self.status = "Paused"
            return True, "paused"

        if cmd == "go":
            if self.game_over:
                self.reset()
            self.running = True
            self.status = "Running"
            return True, "started"

        if self.game_over:
            return False, "game_over"

        cand = DIRECTION_VECTORS[cmd]
        if cand == (-self.direction[0], -self.direction[1]):
            return False, "reversed_180"

        self.pending_direction = cand
        if not self.running:
            self.running = True
            self.status = "Running"
        return True, "accepted"

    def step(self) -> SnakeState:
        """Advance the simulation by one tick if currently running."""
        if not self.running or self.game_over:
            return self.snapshot()

        self.direction = self.pending_direction
        head_x, head_y = self.body[0]
        new_head = (head_x + self.direction[0], head_y + self.direction[1])

        in_bounds = (
            0 <= new_head[0] < self.cols and 0 <= new_head[1] < self.rows
        )
        if not in_bounds:
            self.game_over = True
            self.running = False
            self.status = "Crashed!"
            return self.snapshot()

        will_eat = self.food is not None and new_head == self.food
        collision_body = self.body if will_eat else self.body[:-1]
        if new_head in collision_body:
            self.game_over = True
            self.running = False
            self.status = "Crashed!"
            return self.snapshot()

        self.body.insert(0, new_head)
        self.step_count += 1

        if will_eat:
            self.score += 1
            self.food = self._spawn_food()
            if self.food is None:
                self.won = True
                self.game_over = True
                self.running = False
                self.status = "You Win!"
        else:
            self.body.pop()

        return self.snapshot()

    def snapshot(self) -> SnakeState:
        """Return an isolated copy of the current SnakeState."""
        return SnakeState(
            cols=self.cols,
            rows=self.rows,
            body=list(self.body),
            direction=self.direction,
            pending_direction=self.pending_direction,
            food=self.food,
            score=self.score,
            running=self.running,
            game_over=self.game_over,
            won=self.won,
            status=self.status,
            step_count=self.step_count,
        )


@dataclass(frozen=True)
class GateDecision:
    """Decision record emitted by CommandGate."""

    accepted: bool
    command: str | None
    raw_label: str | None
    confidence: float
    reason: str


class CommandGate:
    """Confidence, VAD RMS, command-subset, and cooldown prediction gate."""

    def __init__(
        self,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        cooldown_ms: float = DEFAULT_COOLDOWN_MS,
        vad_rms_threshold: float = DEFAULT_VAD_RMS_THRESHOLD,
        allowed_commands: Sequence[str] = SNAKE_COMMANDS,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.cooldown_ms = float(cooldown_ms)
        self.vad_rms_threshold = float(vad_rms_threshold)
        if not (
            math.isfinite(self.confidence_threshold)
            and math.isfinite(self.cooldown_ms)
            and math.isfinite(self.vad_rms_threshold)
        ):
            raise ValueError(
                "confidence_threshold, cooldown_ms, and vad_rms_threshold "
                "must be finite."
            )
        self.allowed_commands = tuple(c.lower() for c in allowed_commands)
        self._last_accepted_ms: float | None = None

    def reset(self) -> None:
        """Clear cooldown timestamp state."""
        self._last_accepted_ms = None

    def is_speech(self, waveform: np.ndarray) -> bool:
        """Return True if scaled mono waveform RMS meets VAD threshold."""
        if self.vad_rms_threshold <= 0.0:
            return True
        mono = _to_float_mono(waveform, dtype=np.float64)
        return compute_rms(mono) >= self.vad_rms_threshold

    def evaluate(
        self,
        prediction: CommandPrediction,
        *,
        timestamp_ms: float | None = None,
        waveform: np.ndarray | None = None,
    ) -> GateDecision:
        """Evaluate whether a prediction should drive the Snake game."""
        if waveform is not None and not self.is_speech(waveform):
            return GateDecision(
                accepted=False,
                command=None,
                raw_label=prediction.raw_label,
                confidence=prediction.confidence,
                reason="silence",
            )

        cmd = (
            prediction.command.strip().lower()
            if isinstance(prediction.command, str)
            else None
        )
        if cmd is None or cmd not in self.allowed_commands:
            reason = (
                prediction.reason
                if prediction.reason not in ("accepted", "")
                else "non_command"
            )
            return GateDecision(
                accepted=False,
                command=None,
                raw_label=prediction.raw_label,
                confidence=prediction.confidence,
                reason=reason,
            )

        conf = float(prediction.confidence)
        if not math.isfinite(conf) or conf <= self.confidence_threshold:
            return GateDecision(
                accepted=False,
                command=None,
                raw_label=prediction.raw_label,
                confidence=prediction.confidence,
                reason="low_confidence",
            )

        now_ms = (
            time.monotonic() * 1000.0
            if timestamp_ms is None
            else float(timestamp_ms)
        )
        if not math.isfinite(now_ms):
            raise ValueError(
                f"timestamp_ms must be finite, got {timestamp_ms!r}."
            )
        if (
            self._last_accepted_ms is not None
            and (now_ms - self._last_accepted_ms) < self.cooldown_ms
        ):
            return GateDecision(
                accepted=False,
                command=None,
                raw_label=prediction.raw_label,
                confidence=prediction.confidence,
                reason="cooldown",
            )

        self._last_accepted_ms = now_ms
        return GateDecision(
            accepted=True,
            command=cmd,
            raw_label=prediction.raw_label,
            confidence=prediction.confidence,
            reason="accepted",
        )


class VoiceSnakeController:
    """Glue controller binding an injected CommandPredictor to SnakeGame."""

    def __init__(
        self,
        predictor: CommandPredictor,
        game: SnakeGame | None = None,
        gate: CommandGate | None = None,
        history_limit: int = 30,
    ) -> None:
        self.predictor = predictor
        self.game = game if game is not None else SnakeGame()
        self.gate = gate if gate is not None else CommandGate()
        self.history_limit = max(1, int(history_limit))
        self.history: list[dict[str, Any]] = []
        self.last_prediction: CommandPrediction | None = None

    def set_predictor(self, predictor: CommandPredictor) -> None:
        """Swap the active CommandPredictor via dependency injection."""
        self.predictor = predictor

    def reset(self, seed: int | None = None) -> SnakeState:
        """Reset game state, gate cooldown, and telemetry history."""
        state = self.game.reset(seed=seed)
        self.gate.reset()
        self.history.clear()
        self.last_prediction = None
        return state

    def tick(self) -> SnakeState:
        """Advance the underlying SnakeGame by one tick."""
        return self.game.step()

    def process_input(
        self,
        audio_or_cmd: np.ndarray | str,
        *,
        sample_rate: int = SAMPLE_RATE,
        timestamp_ms: float | None = None,
        bypass_gate: bool = False,
        auto_step: bool = False,
        source: str = "unknown",
    ) -> dict[str, Any]:
        """Run VAD + predictor + CommandGate and apply accepted commands.

        Args:
            audio_or_cmd: Raw waveform array or simulated command string.
            sample_rate: Input waveform sampling rate in Hz.
            timestamp_ms: Optional monotonic timestamp for cooldown gating.
            bypass_gate: If True, skip confidence/cooldown gating for manual
                simulated/keyboard commands while still honoring allowed words.
            auto_step: If True, immediately call ``game.step()`` after an
                accepted command.
            source: Telemetry label for the input channel.

        Returns:
            Structured dictionary containing ``prediction``, ``gate``,
            ``applied``, ``apply_reason``, and ``state``.
        """
        now_ms = (
            time.monotonic() * 1000.0
            if timestamp_ms is None
            else float(timestamp_ms)
        )
        if not math.isfinite(now_ms):
            raise ValueError(
                f"timestamp_ms must be finite, got {timestamp_ms!r}."
            )
        is_audio = not isinstance(audio_or_cmd, str)

        if is_audio and not bypass_gate:
            if not self.gate.is_speech(audio_or_cmd):
                prediction = CommandPrediction(
                    command=None,
                    raw_label="silence",
                    confidence=0.0,
                    probs={},
                    latency_ms=0.0,
                    frontend_features=None,
                    model_name=self.predictor.name,
                    frontend_name=self.predictor.frontend_name,
                    reason="silence",
                )
                decision = GateDecision(
                    accepted=False,
                    command=None,
                    raw_label="silence",
                    confidence=0.0,
                    reason="silence",
                )
            else:
                prediction = self.predictor.predict(
                    audio_or_cmd, sample_rate=sample_rate
                )
                decision = self.gate.evaluate(
                    prediction, timestamp_ms=now_ms, waveform=audio_or_cmd
                )
        else:
            prediction = self.predictor.predict(
                audio_or_cmd, sample_rate=sample_rate
            )
            if bypass_gate:
                cmd = (
                    prediction.command.strip().lower()
                    if isinstance(prediction.command, str)
                    else None
                )
                allowed = cmd is not None and cmd in self.gate.allowed_commands
                decision = GateDecision(
                    accepted=allowed,
                    command=cmd if allowed else None,
                    raw_label=prediction.raw_label,
                    confidence=prediction.confidence,
                    reason="bypassed" if allowed else "non_command",
                )
            else:
                decision = self.gate.evaluate(
                    prediction, timestamp_ms=now_ms, waveform=None
                )

        if decision.accepted:
            applied, apply_reason = self.game.apply_command(decision.command)
            if applied and auto_step:
                self.game.step()
        else:
            applied = False
            apply_reason = decision.reason

        self.last_prediction = prediction
        record = {
            "timestamp_ms": round(now_ms, 1),
            "source": source,
            "model": prediction.model_name,
            "frontend": prediction.frontend_name,
            "raw_label": prediction.raw_label or "-",
            "command": decision.command or "-",
            "confidence": round(float(prediction.confidence), 3),
            "latency_ms": round(float(prediction.latency_ms), 2),
            "accepted": decision.accepted,
            "applied": applied,
            "reason": apply_reason if decision.accepted else decision.reason,
        }
        self.history.append(record)
        if len(self.history) > self.history_limit:
            self.history = self.history[-self.history_limit :]

        return {
            "prediction": prediction,
            "gate": decision,
            "applied": applied,
            "apply_reason": apply_reason,
            "state": self.game.snapshot(),
        }
