"""闲聊、工具问答与记忆。"""
from __future__ import annotations

import asyncio

from app.core.sessions import normalize_history


def test_normalize_history_merges_adjacent_assistant():
    items = [
        {"role": "assistant", "content": "你好，我是小轮。"},
        {"role": "user", "content": "向前走2步然后查成都天气"},
        {"role": "assistant", "content": "往前走了一步，天气待会儿查哈～"},
        {"role": "assistant", "content": "成都现在有烟雾霾。"},
        {"role": "user", "content": "谢谢"},
        {"role": "assistant", "content": "不客气。"},
    ]
    got = normalize_history(items)
    assert [item["role"] for item in got] == ["user", "assistant", "user", "assistant"]
    assert got[1]["content"] == "往前走了一步，天气待会儿查哈～\n成都现在有烟雾霾。"
    assert got[3]["content"] == "不客气。"


async def test_unsupported_action_falls_back_to_chat(robot):
    await robot.chat("你会跳舞吗")
    end = await robot.wait_chat_end()
    assert "暂时做不到" in end["data"]["content"]
    assert not any(m.get("type") == "task" for m in robot.history)


async def test_weather_tool_returns_sources(robot):
    await robot.chat("北京今天天气怎么样")
    end = await robot.wait_chat_end()
    content = end["data"]["content"]
    assert "北京" in content
    assert end["data"]["sources"], "天气回答应带来源"


async def test_stock_search_returns_sources(robot):
    await robot.chat("贵州茅台股价")
    end = await robot.wait_chat_end()
    assert "贵州茅台" in end["data"]["content"]
    assert end["data"]["sources"], "股票回答应带来源"


async def test_task_query_without_task(robot):
    await robot.chat("现在在做什么")
    end = await robot.wait_chat_end()
    assert "没有正在执行的任务" in end["data"]["content"]


async def test_remember_and_forget(server, robot):
    await robot.chat("记住我喜欢轻音乐")
    end = await robot.wait_chat_end()
    assert "记住" in end["data"]["content"]

    memories = await server.rest.get("/memories")
    assert any("轻音乐" in item["content"] for item in memories["items"])

    await robot.chat("忘掉刚才那条")
    end = await robot.wait_chat_end()
    assert "忘掉" in end["data"]["content"] or "已" in end["data"]["content"]
    memories = await server.rest.get("/memories")
    assert not any("轻音乐" in item["content"] for item in memories["items"])


async def test_memory_summary_runs_after_threshold(server, robot):
    await robot.chat("我叫小明")
    await robot.wait_chat_end()
    await robot.chat("我住在杭州")
    await robot.wait_chat_end()
    await robot.chat("我喜欢看电影")
    await robot.wait_chat_end()
    # 第三个 turn 触发总结（阈值 3）
    entries = []
    for _ in range(50):
        data = await server.rest.get("/memories", params={"limit": 20})
        entries = data["items"]
        if any("小明" in item["content"] or "杭州" in item["content"] for item in entries):
            break
        await asyncio.sleep(0.1)
    assert any("小明" in item["content"] for item in entries)
    assert any("杭州" in item["content"] for item in entries)
