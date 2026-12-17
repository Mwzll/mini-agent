"""
上下文压缩测试：token 估算、双上限裁剪、system 保留。
"""

from src.context.trimmer import compact_history, estimate_tokens


def _history(rounds: int) -> list[dict]:
    """构造 system + N 轮 user/assistant 对话。"""
    msgs = [{"role": "system", "content": "你是一个助手"}]
    for i in range(rounds):
        msgs.append({"role": "user", "content": f"问题 {i + 1}"})
        msgs.append({"role": "assistant", "content": f"回答 {i + 1}"})
    return msgs


class TestTokenEstimate:
    """token 估算"""

    def test_empty(self):
        assert estimate_tokens([]) == 0

    def test_system_only_positive(self):
        msgs = [{"role": "system", "content": "你是一个助手"}]
        assert estimate_tokens(msgs) > 0

    def test_more_rounds_more_tokens(self):
        """轮数越多估算越大"""
        assert estimate_tokens(_history(6)) > estimate_tokens(_history(3))


class TestCompact:
    """压缩行为"""

    def test_system_always_kept(self):
        """无论怎么裁剪，system 都在首位"""
        msgs = _history(50)
        out = compact_history(msgs, round_cap=3, token_cap=99999)
        assert out[0]["role"] == "system"

    def test_round_cap_keeps_recent(self):
        """轮次上限：只留最近几轮，且最新的轮次完整"""
        msgs = _history(10)
        out = compact_history(msgs, round_cap=3, token_cap=99999)

        user_count = sum(1 for m in out if m["role"] == "user")
        assert user_count <= 3
        assert "问题 10" in out[-2]["content"]

    def test_token_cap_shrinks(self):
        """token 预算减半时应删掉部分旧轮次"""
        msgs = _history(5)
        budget = estimate_tokens(msgs) // 2
        out = compact_history(msgs, round_cap=999, token_cap=budget)
        assert estimate_tokens(out) <= budget or len(out) <= 2

    def test_under_limit_no_change(self):
        """未超限时不改动消息列表"""
        msgs = _history(2)
        size = len(msgs)
        compact_history(msgs, round_cap=10, token_cap=99999)
        assert len(msgs) == size

    def test_system_only_does_not_explode(self):
        """只有 system、预算极低时不崩溃也不误删"""
        msgs = [{"role": "system", "content": "你是一个助手"}]
        compact_history(msgs, round_cap=1, token_cap=1)
        assert len(msgs) >= 1
