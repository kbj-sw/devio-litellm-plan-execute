"""Reflexion パターン: 自己批判ループによる出力品質向上。

生成 -> 批評 -> 再生成 を繰り返す。エッセイや要約など、品質が
反復で改善するタスクに向く。
"""

from typing import TypedDict

import litellm
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_litellm import ChatLiteLLM
from langgraph.graph import END, START, StateGraph

litellm.modify_params = True

# Generator: ドラフトを書く
generator_llm = ChatLiteLLM(model="openai/gpt-5-mini")
# Reflector: 批評する。判断系なので中程度モデル
reflector_llm = ChatLiteLLM(model="anthropic/claude-sonnet-4-6")

MAX_ITERATIONS = 3


class State(TypedDict):
    task: str
    draft: str
    critique: str
    iteration: int
    is_acceptable: bool


GENERATOR_PROMPT = """\
あなたは執筆者です。与えられたタスクに対する文章を作成してください。
以前の批評がある場合は、それを反映して改善してください。
"""

REFLECTOR_PROMPT = """\
あなたは厳しいレビュアーです。提示された文章を以下の観点で評価してください:
- タスクへの適合性
- 論理性・構成
- 簡潔さ・読みやすさ

最後に「ACCEPT」または「REVISE」のいずれかを必ず1行で返してください。
REVISEの場合は具体的な改善点を箇条書きで列挙してください。
"""


def generator_node(state: State) -> dict:
    """ドラフトを生成（または批評を反映して再生成）。"""
    user_content = f"タスク: {state['task']}"
    if state["critique"]:
        user_content += f"\n\n前回の批評:\n{state['critique']}\n\n上記を反映して書き直してください。"
    response = generator_llm.invoke([SystemMessage(content=GENERATOR_PROMPT), HumanMessage(content=user_content)])
    print(f"\n[Generator#{state['iteration'] + 1}] ドラフト生成")
    return {
        "draft": str(response.content),
        "iteration": state["iteration"] + 1,
    }


def reflector_node(state: State) -> dict:
    """ドラフトを批評し、ACCEPT/REVISE を判定する。"""
    response = reflector_llm.invoke(
        [
            SystemMessage(content=REFLECTOR_PROMPT),
            HumanMessage(content=f"タスク: {state['task']}\n\nドラフト:\n{state['draft']}"),
        ]
    )
    text = str(response.content)
    is_acceptable = "ACCEPT" in text.upper().splitlines()[-1] if text.strip() else False
    if "ACCEPT" in text.upper() and "REVISE" not in text.upper():
        is_acceptable = True
    print(f"  [Reflector] {'ACCEPT' if is_acceptable else 'REVISE'}")
    return {"critique": text, "is_acceptable": is_acceptable}


def should_continue(state: State) -> str:
    if state["is_acceptable"]:
        return "end"
    if state["iteration"] >= MAX_ITERATIONS:
        return "end"
    return "regenerate"


graph = StateGraph(State)
graph.add_node("generator", generator_node)
graph.add_node("reflector", reflector_node)

graph.add_edge(START, "generator")
graph.add_edge("generator", "reflector")
graph.add_conditional_edges(
    "reflector",
    should_continue,
    {"regenerate": "generator", "end": END},
)

app = graph.compile()


result = app.invoke(
    {
        "task": "AIエージェントの今後の展望を、技術者でない読者向けに3行で説明する文章を書いてください",
        "draft": "",
        "critique": "",
        "iteration": 0,
        "is_acceptable": False,
    }
)

print("\n=== 最終ドラフト ===")
print(result["draft"])
print(f"\n反復回数: {result['iteration']}")
