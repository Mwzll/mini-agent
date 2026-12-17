"""
执行轨迹模块。
记录一次请求内每一步工具调用的参数、结果、耗时与成败，
同时用于 API 响应回传与日志落盘。
"""

import time
from dataclasses import dataclass, field

_CUT = 200  # 结果与答案在轨迹里的截断长度


@dataclass
class CallRecord:
    """
    单次工具调用的记录。

    seq: 第几轮循环
    tool: 工具名
    args: 传给工具的参数
    output: 工具返回文本（截断）
    elapsed_ms: 执行耗时（毫秒）
    status: success / error
    at: 记录时间戳
    """
    seq: int
    tool: str
    args: dict
    output: str
    elapsed_ms: float
    status: str
    at: float


@dataclass
class RunRecord:
    """一次 Agent 请求的聚合轨迹。"""
    session_id: str
    calls: list[CallRecord] = field(default_factory=list)
    total_calls: int = 0
    total_ms: float = 0.0
    answer: str = ""


class TraceRecorder:
    """
    轻量轨迹记录器。

    begin_call / end_call 成对出现，两者之间正好夹着工具执行段，
    end 时即可算出单次耗时；close 收尾时汇总全程数据。
    """

    def __init__(self, session_id: str) -> None:
        self._record = RunRecord(session_id=session_id)
        self._starts: dict[int, float] = {}
        self._pending: dict[int, tuple[str, dict]] = {}
        self._t0 = time.time()

    def begin_call(self, seq: int, tool: str, args: dict) -> None:
        """标记一次调用开始。"""
        self._starts[seq] = time.time()
        self._pending[seq] = (tool, args)

    def end_call(self, seq: int, output: str, status: str) -> None:
        """标记调用结束，落一条 CallRecord。"""
        started = self._starts.pop(seq, time.time())
        elapsed = (time.time() - started) * 1000
        tool, args = self._pending.pop(seq, ("unknown", {}))

        self._record.calls.append(
            CallRecord(
                seq=seq,
                tool=tool,
                args=args,
                output=output[:_CUT],
                elapsed_ms=round(elapsed, 1),
                status=status,
                at=time.time(),
            )
        )

    def close(self, answer: str) -> None:
        """请求收尾：汇总调用数、总耗时与最终回答。"""
        self._record.total_calls = len(self._record.calls)
        self._record.total_ms = round((time.time() - self._t0) * 1000, 1)
        self._record.answer = answer[:_CUT]

    def render(self) -> str:
        """渲染为可读的多行轨迹文本。"""
        lines = [
            f"[trace] session={self._record.session_id} "
            f"calls={self._record.total_calls} "
            f"cost={self._record.total_ms}ms",
        ]
        for item in self._record.calls:
            args_short = str(item.args)[:60]
            output_short = item.output[:60]
            lines.append(
                f"  #{item.seq} {item.tool}({args_short}) "
                f"→ [{item.status}] {output_short} ({item.elapsed_ms}ms)"
            )
        if self._record.answer:
            lines.append(f"  answer: {self._record.answer[:100]}")
        return "\n".join(lines)
