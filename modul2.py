import time
from typing import Literal
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field



def build_llm(model_name: str = "qwen3.5:4b", timeout_sec: float = 15.0, retries: int = 2, num_ctx: int = 2048) -> ChatOllama:

    return ChatOllama(
        model=model_name,
        temperature=0,
        max_retries=retries,
        client_kwargs={'timeout': timeout_sec},
        num_ctx=num_ctx,
    )

llm = build_llm("llama3.2")




def chat_with_history(history: list, user_text: str) -> tuple[str, list, dict]:

    messages = [
        SystemMessage(content="Tum ek helpful Hinglish AI Assistant ho. Jawab crisp or clear do."),
        *history,
        HumanMessage(content=user_text),
    ]

    t0 = time.perf_counter()
    ai_msg = llm.invoke(messages)
    elapsed = round(time.perf_counter() - t0, 3)

    usage = getattr(ai_msg, "usage_metadata", None) or {}
    finish_reason = (ai_msg.response_metadata or {}).get("done_reason", "unknown")

    update_history = [*history, HumanMessage(content=user_text), AIMessage(content=ai_msg.content)]
    meta = {
        'sec':elapsed,
        'input_tokens': usage.get('input_tokens',0),
        'output_tokens': usage.get('output_tokens', 0),
        'finish_reason': finish_reason,
    }

    return ai_msg.content.strip(), update_history, meta

def stream_with_ttft(question: str) -> dict:
    start = time.perf_counter()
    ttft = None
    chunks = []

    try:
        for chunk in llm.stream([HumanMessage(content=question)]):
            if ttft is None:
                ttft = round(time.perf_counter() - start, 3)
            chunks.append(chunk.content)

    except Exception as exc:
        partial = "".join(chunks).strip()
        return {
            'ttft_sec': ttft,
            'total_sec': round(time.perf_counter() - start, 3),
            'answer': partial or 'Service abhi busy hai kuch der baad try karen',
            'error': str(exc),
        }
    return {
        'ttft_sec': ttft,
        'total_sec': round(time.perf_counter() - start, 3),
        'answer': "".join(chunks).strip(),
        'error': None,
    }




class TicketSummary(BaseModel):
    category: Literal['billing', 'bug', 'feature', 'other'] = Field(description='Ticket Category')
    priority: Literal['low', 'medium', 'high'] = Field(description='Urgency level')
    short_note: str = Field(description='One line Hinglish Summary')

def extract_structured_ticket(ticket_text: str) -> TicketSummary:
    structured_text = llm.with_structured_output(TicketSummary)

    return structured_text.invoke(f"Extract structured informatiob from this ticket:\n {ticket_text}")




@tool
def calculate_discount(price: float, discount_percentage: float) -> str:
    """Calculate final discount after discount percentage."""
    if price < 0 or not (0 <= discount_percentage <= 80):
        return "invalid input: price >= 0 aur discount_percentage 0 se 80 ke beech hona chahiye."
    final_price = price * (1 - discount_percentage / 100)
    return f"Final Price : {final_price:.2f}"

def run_tool_demo(query: str) -> str:
    model_with_tools = llm.bind_tools([calculate_discount])
    msgs = [
        SystemMessage(content='Jab bhi discount ya math calculation ho, khud calculate mat karo—hamesha calculate_discount tool call karo..'),
        HumanMessage(content=query),
    ]

    first_ai = model_with_tools.invoke(msgs)
    msgs.append(first_ai)

    tool_map = {"calculate_discount": calculate_discount}
    for call in getattr(first_ai, "tool_calls", []) or []:
        tool_fn = tool_map.get(call['name'])
        if tool_fn:
            tool_out = tool_fn.invoke(call["args"])
            msgs.append(ToolMessage(content=str(tool_out), tool_call_id=call['id']))

    final_ai = model_with_tools.invoke(msgs)
    return final_ai.content.strip()



def chained_router_answer(question: str) -> str:
    t0 = time.perf_counter()
    route_prompt = ChatPromptTemplate.from_template(
        "Classsify into One word only (code or concept): {q}"
    )

    route = (route_prompt | llm).invoke({"q":question}).content.strip().lower()
    route = "code" if "code" in route else "concept"

    answer_prompt = ChatPromptTemplate.from_template(
        "Mode: {mode}. Give a concise Hinglish explanation for: {q}"
    )
    answer = (answer_prompt | llm).invoke({"mode":route, 'q':question}).content.strip().lower()
    return {
        'trace_step': "classify_then_answer",
        'route': route,
        'sec': round(time.perf_counter() - t0, 3),
        'answer': answer,
    }



def process_batch_with_logs(items: list[str], max_concurrency: int = 2, price_per_1m: float = 0.0) -> dict:

    est_tokens = sum(len(x) for x in items) // 4
    est_cost = (est_tokens / 1_000_000) * price_per_1m

    batch_prompt = ChatPromptTemplate.from_template("Summarize in 10 word only in Hinglish. {text}")
    chain = batch_prompt | llm
    payload = [{"text": x} for x in items]

    t0 = time.perf_counter()
    raw_result = chain.batch(
        payload,
        config={'max_concurrency': max_concurrency, 'return_exceptions': True},
    )

    elapsed = round(time.perf_counter() - t0, 3)

    cleaned = []
    errors = 0
    total_tokens = 0

    for item in raw_result:
        if isinstance(item, Exception):
            errors += 1
            cleaned.append(f"ERROR : {item}")
        else:
            cleaned.append(item.content.strip())
            usage = getattr(item, "usage_metadata", None) or {}
            total_tokens += usage.get('total_tokens', 0)

    actual_cost = (total_tokens / 1_000_000) * price_per_1m
    return {
        "est_tokens_before_run":est_tokens,
        "est_cost_before_run": est_cost,
        "total_sec": elapsed,
        "errors":errors,
        "total_tokens":total_tokens,
        "actual_cost":actual_cost,
        "result": cleaned,
    }


if __name__ == "__main__":
    try:
        chat_hist = []
        ans1, chat_hist, meta1 = chat_with_history(chat_hist, "Mera Name Zaynul hai.")
        ans2, chat_hist, meta2 = chat_with_history(chat_hist, "Mera Name kiya hai?")
        print("Memory:", ans2, "| Meta: ", meta2)

        print("stream", stream_with_ttft("Streaming ka ek fayda bato?"))

        ticket = extract_structured_ticket("Payment double cut gya aur order bhi cancel ho gya.")
        print("Structured:", ticket.model_dump())

        print("Tool use:", run_tool_demo("1000 ka item  par 20 percent discount ke baad kitna hoga? "))
        print("chain:", chained_router_answer("max_concurrency kiya hota hai?"))

        batch_report = process_batch_with_logs(
            ["App fast hai", "Login slow hai", "Refund time per mila"],
            max_concurrency=2,
        )

        print("Batc & logs:", batch_report)

    except Exception as exc:
        print("Assistant abhi avilable nhi hai kuch der baad try karein....")
