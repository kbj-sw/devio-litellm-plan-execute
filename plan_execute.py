"""Plan-and-Execute エージェントの実装。

ReActが「考える→1ツール呼ぶ」を繰り返すのに対し、Plan-and-Executeは
最初に計画を立てて実行→必要なら再計画、というフローを取る。
"""

from typing import TypedDict

import litellm
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM
from langgraph.graph import END, START, StateGraph

litellm.modify_params = True


# =============================================
# ツール: Executor が利用する
# =============================================
@tool
def get_population(city: str) -> str:
    """都市の人口を返します。"""
    data = {
        "東京": "約1,400万人",
        "ニューヨーク": "約830万人",
        "ロンドン": "約900万人",
        "上海": "約2,500万人",
    }
    return data.get(city, f"{city}の人口データはありません")


@tool
def calculate(expression: str) -> str:
    """数式を計算します。"""
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return "エラー: 許可されていない文字"
    try:
        return str(eval(expression))  # noqa: S307
    except Exception as e:
        return f"計算エラー: {e}"


# =============================================
# モデル: ロールごとに使い分ける
# =============================================
# Planner: 計画立案。質の高い思考を求めるので高性能モデル
planner_llm = ChatLiteLLM(model="openai/gpt-5.4")
# Executor: 単純なステップ実行なので安価・高速モデル
executor_llm = ChatLiteLLM(model="openai/gpt-5-mini")
# Replanner: 進捗を見て再計画。中程度の知性で十分
replanner_llm = ChatLiteLLM(model="anthropic/claude-sonnet-4-6")

# Executor は ReAct エージェントとして実行
executor_agent = create_agent(
    model=executor_llm,
    tools=[get_population, calculate],
    system_prompt="あなたはステップ実行担当。与えられたサブタスクをツールを使って解決し、結果だけ返してください。",
)


# =============================================
# ステート定義
# =============================================
class State(TypedDict):
    task: str
    plan: list[str]  # 残りのステップ
    past_steps: list[tuple[str, str]]  # (step, result)
    response: str


# =============================================
# Planner ノード: 初回の計画を立てる
# =============================================
PLANNER_PROMPT = """\
あなたはタスクを段階的に分解するプランナーです。
ユーザーのタスクを解決するための具体的なステップを 3〜5 個列挙してください。
各ステップは独立して実行可能な粒度にしてください。

出力形式: 1行に1ステップ。番号や記号は付けない。
"""


def planner_node(state: State) -> dict:
    response = planner_llm.invoke([SystemMessage(content=PLANNER_PROMPT), HumanMessage(content=state["task"])])
    plan = [s.strip() for s in str(response.content).strip().split("\n") if s.strip()]
    print(f"\n[Plan] {len(plan)} ステップ:")
    for i, step in enumerate(plan, 1):
        print(f"  {i}. {step}")
    return {"plan": plan, "past_steps": []}


# =============================================
# Executor ノード: 計画の先頭ステップを実行する
# =============================================
def executor_node(state: State) -> dict:
    if not state["plan"]:
        return {}
    current_step = state["plan"][0]
    result = executor_agent.invoke({"messages": [HumanMessage(content=current_step)]})
    answer = str(result["messages"][-1].content)
    print(f"  [Execute] {current_step} -> {answer[:60]}")
    return {
        "plan": state["plan"][1:],
        "past_steps": state["past_steps"] + [(current_step, answer)],
    }


# =============================================
# Replanner ノード: 完了/再計画を判断する
# =============================================
REPLANNER_PROMPT = """\
あなたは進捗を見て次の行動を決める判断者です。

これまでの実行結果を踏まえて、以下のいずれかを返してください:
- 「FINISH」 + 改行 + ユーザーへの最終回答  （タスク完了の場合）
- 「CONTINUE」 + 改行 + 残りのステップを箇条書き  （まだ実行が必要な場合）

判断基準:
- 残りの計画ステップが空でも、結果を統合して回答すれば良いだけならFINISH
- 元のタスクに対する答えが既に出ているならFINISH
- 抜けがある、追加調査が必要ならCONTINUE
"""


def replanner_node(state: State) -> dict:
    history = "\n".join(f"- {step}\n  -> {result}" for step, result in state["past_steps"])
    remaining = "\n".join(f"- {s}" for s in state["plan"]) or "(なし)"
    response = replanner_llm.invoke(
        [
            SystemMessage(content=REPLANNER_PROMPT),
            HumanMessage(content=f"タスク: {state['task']}\n\n実行済み:\n{history}\n\n残り計画:\n{remaining}"),
        ]
    )
    text = str(response.content).strip()
    if text.upper().startswith("FINISH"):
        body = text.split("\n", 1)[1] if "\n" in text else ""
        print("\n[Replanner] FINISH")
        return {"response": body.strip(), "plan": []}

    # CONTINUE: 残りステップを更新
    lines = text.split("\n")[1:]
    new_plan = [line.lstrip("- *・").strip() for line in lines if line.strip()]
    print(f"\n[Replanner] CONTINUE - 残り {len(new_plan)} ステップ")
    return {"plan": new_plan}


# =============================================
# 条件分岐: Replanner 後に終了か継続か
# =============================================
def should_end(state: State) -> str:
    if state.get("response"):
        return "end"
    return "continue"


# =============================================
# グラフ構築
# =============================================
graph = StateGraph(State)
graph.add_node("planner", planner_node)
graph.add_node("executor", executor_node)
graph.add_node("replanner", replanner_node)

graph.add_edge(START, "planner")
graph.add_edge("planner", "executor")
graph.add_edge("executor", "replanner")
graph.add_conditional_edges(
    "replanner",
    should_end,
    {"continue": "executor", "end": END},
)

app = graph.compile()


# =============================================
# 実行
# =============================================
result = app.invoke(
    {
        "task": "東京とニューヨークの人口の合計と差を計算してください",
        "plan": [],
        "past_steps": [],
        "response": "",
    }
)

print("\n=== 最終回答 ===")
print(result["response"])
