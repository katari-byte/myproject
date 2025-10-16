from __future__ import annotations

from typing import List

try:
	from langchain_community.chat_models import ChatOpenAI  # type: ignore
	external_llm_available = True
except Exception:  # pragma: no cover
	external_llm_available = False


DEFAULT_EXPLANATION = (
	"The student is flagged due to a combination of indicators such as low grades,"
	" reduced attendance, limited LMS activity, and missing assignments."
)


def generate_explanation(student_id: str, reasons: List[str], risk_score: float) -> str:
	if external_llm_available:
		try:
			model = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
			prompt = (
				f"Create a concise educator-friendly explanation (<=80 words) for student {student_id}. "
				f"Risk score: {risk_score:.2f}. Reasons: {', '.join(reasons)}. "
				"Offer supportive, non-punitive language."
			)
			resp = model.invoke(prompt)  # type: ignore[attr-defined]
			text = getattr(resp, "content", None) or str(resp)
			return text.strip()
		except Exception:
			pass
	return f"Risk {risk_score:.2f}. " + ", ".join(reasons) + ". " + DEFAULT_EXPLANATION
