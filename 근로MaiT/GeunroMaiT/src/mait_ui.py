"""근로 MaiT 상담 화면 (코랩용)  사용법: import mait_ui; mait_ui.launch(bot, CONTRACT)"""
import re

_HAN = "가-힣"
_TAIL = r"(?=$|[^가-힣]|은|는|이|가|을|를|과|와|의|에게|님|씨)"

_NUM_RULES = [
    ("주민등록번호", r"(?<!\d)\d{6}\s*-\s*[1-8]\d{6}(?!\d)", "[주민번호]"),
    ("사업자번호", r"(?<!\d)\d{3}-\d{2}-\d{5}(?!\d)", "[사업자번호]"),
    ("전화번호", r"(?<!\d)0\d{1,2}[-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)", "[전화번호]"),
    ("이메일", r"[\w.+-]+@[\w-]+\.[\w.]+", "[이메일]"),
    ("계좌번호", r"(?<=은행)\s*\d[\d-]{9,19}", " [계좌번호]"),
]
_ADDR = re.compile(r"(주\s*소\s*:\s*)([^\n(]+)")
_WORKER = re.compile(r"(성\s*명\s*:\s*)([가-힣]{2,4})")
_BOSS = re.compile(r"(대\s*표\s*자\s*:\s*)([가-힣]{2,4})")
_INTRO = re.compile(r"([가-힣]{2,4})\s*\(이하\s*[\"“”']?근로자")


def mask_pii(text):
    """개인정보를 가린 글과 {종류: 개수}를 돌려줌."""
    found = {}

    def add(kind, n=1):
        found[kind] = found.get(kind, 0) + n

    names = {}
    for m in _WORKER.finditer(text):
        names[m.group(2)] = "[근로자명]"
    for m in _BOSS.finditer(text):
        names[m.group(2)] = "[대표자명]"
    for m in _INTRO.finditer(text):
        names.setdefault(m.group(1), "[근로자명]")

    def addr(m):
        if not m.group(2).strip():
            return m.group(0)
        add("주소")
        return m.group(1) + "[주소]"

    text = _ADDR.sub(addr, text)
    for kind, pat, tok in _NUM_RULES:
        text, n = re.subn(pat, tok, text)
        if n:
            add(kind, n)
    for name in sorted(names, key=len, reverse=True):
        pat = rf"(?<![{_HAN}]){re.escape(name)}{_TAIL}"
        text, n = re.subn(pat, names[name], text)
        if n:
            add("이름", n)
    return text, found


def mask_notice(found):
    if not found:
        return ""
    parts = [f"{k} {v}개" for k, v in found.items()]
    return "🔒 개인정보 보호를 위해 " + ", ".join(parts) + "를 가렸어요."

# ── 근로 MaiT 상담 화면 ─────────────────────
import re
import json
import html as _html
import ipywidgets as W
from IPython.display import display, HTML


# ---------- AI 호출 ----------
def _chat(bot, system, messages, max_tokens=1200):
    if getattr(bot, "local", None) is not None:
        out = bot.local.chat(
            system, messages, max_new_tokens=max_tokens
        )
        return out or ""
    r = bot.client.messages.create(
        model=bot.model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    )
    return r.content[0].text if r.content else ""


def _parse(raw):
    """AI 답에서 JSON을 꺼냄. 실패하면 글 그대로."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if isinstance(d, dict) and d.get("message"):
                return d
        except Exception:
            pass
    return {"message": (raw or "").strip(), "choices": []}


# ---------- 오류를 쉬운 말로 ----------
QUOTA_MSG = ("이번 달에 쓸 수 있는 AI 사용량을 모두 써서 지금은 "
             "답변을 드릴 수 없어요 😢 다음 달에 사용량이 다시 채워지면 "
             "이어서 상담할 수 있어요. 급하면 학교 팩트챗 담당자에게 "
             "사용량 추가를 문의해 주세요.")


def friendly_error(e):
    """오류를 사용자용 문장과 종류로 바꿈. (문장, 종류)"""
    t = str(e).lower()
    if "402" in t or "quota" in t or "credit" in t:
        return QUOTA_MSG, "quota"
    if "401" in t or "auth" in t or "api key" in t or "bearer" in t:
        return ("AI 연결 열쇠(API 키)에 문제가 있어서 답변을 드릴 수 "
                "없어요. 관리자에게 키 설정을 확인해 달라고 해 주세요."), "auth"
    if "429" in t or "rate" in t or "too many" in t:
        return ("지금 요청이 몰려서 잠깐 쉬어야 해요. 30초쯤 뒤에 "
                "다시 눌러 주세요."), "rate"
    if "timeout" in t or "timed out" in t or "connect" in t:
        return ("인터넷 연결이 잠깐 끊겼어요. 잠시 뒤에 다시 "
                "시도해 주세요."), "net"
    if any(c in t for c in ("500", "502", "503", "504", "overloaded")):
        return ("AI 서버가 잠깐 바빠요. 조금 뒤에 다시 시도해 "
                "주세요."), "server"
    return ("답변을 만드는 중에 문제가 생겼어요. 잠시 뒤에 다시 "
            "시도해 주세요."), "other"


# ---------- 비슷한 사례 찾기 ----------
def find_cases(bot, query, k=2):
    idx = getattr(bot, "idx", {}) or {}
    pack = idx.get("interpretation")
    if not pack or not query:
        return []
    df, bm, _de = pack
    out = []
    for i, _score in bm.search(query, k):
        row = df.iloc[i]
        cid = row["chunk_id"] if "chunk_id" in row else ""
        out.append({"id": cid, "text": str(row["text"])[:1500]})
    return out


# ---------- AI에게 주는 상담 규칙 ----------
COUNSEL_SYSTEM = """
너는 청년 근로자를 돕는 근로계약 상담 선배 '마이티'야.
사람과 사람이 대화하듯 짧고 따뜻하게 말해.

[대화 규칙]
1. 한 번에 핵심 하나만. 답은 3문장 이내.
2. 질문은 한 번에 하나만 하고, 꼬리 질문으로 이어 가.
3. 결론을 서두르지 말고, 필요한 정보가 없으면 먼저 물어봐.
4. 법 조문 번호와 어려운 법률 용어는 쓰지 마.
   꼭 필요하면 쉬운 말로 바꿔 (예: 휴게→쉬는 시간).
5. 사용자 상황(학생·취업 준비·직장인, 서명 여부)에 맞게
   현실적으로 할 수 있는 대응을 알려 줘.
6. '불법이다'라고 단정하지 말고, 확인하거나 말해 볼
   방법을 알려 줘.
7. 아래 [점검 결과]와 [사례]에 없는 사실은 지어내지 마.
8. 이름·연락처 같은 개인정보는 다시 말하지 마.

[출력 형식] 반드시 JSON 하나만 출력해.
{"message": "사용자에게 할 말",
 "choices": ["사용자가 누를 짧은 답 2~4개"],
 "recommended": 0,
 "topic": "지금 이야기 중인 주제 (예: 주휴수당)"}
- choices는 사용자가 그대로 말할 법한 짧은 문장(15자 이내).
- recommended는 가장 추천하는 choices 번호(0부터).
"""

EASY_SYSTEM = """
아래 상담 답변을 초등학생도 이해할 수 있게 다시 말해 줘.
2~3문장, 쉬운 말만, 조문 번호 금지, 없는 내용 추가 금지.
JSON 말고 그냥 글로만 답해.
"""

BOSS_SYSTEM = """
사용자가 사장님께 정중하게 꺼낼 수 있는 말을 2개 만들어 줘.
사용자 상황에 맞게, 부드럽지만 분명하게.
각 문장은 한 줄. 번호를 붙여서 글로만 답해.
"""

CASE_SYSTEM = """
아래 [사례]를 보고 사용자 상황과 비슷한 점을 2~3문장으로
쉽게 설명해 줘. 사례에 없는 내용은 지어내지 마.
마지막에 '(출처: 고용노동부 상담·해석 사례)'를 붙여.
JSON 말고 그냥 글로만 답해.
"""


# ---------- 화면 모양 ----------
STYLE = """
<style>
.mait-log {padding:16px; background:#fafafa; border:1px solid #e5e5e5;
  border-top:none; max-height:520px; overflow-y:auto;
  font-family:'Pretendard','Apple SD Gothic Neo','Noto Sans KR',sans-serif;}
.mait-head {background:#111; color:#fff; padding:14px 18px;
  border-radius:16px 16px 0 0; font-size:16px; font-weight:700;
  letter-spacing:-0.2px;
  font-family:'Pretendard','Apple SD Gothic Neo','Noto Sans KR',sans-serif;}
.mait-head small {display:block; font-weight:400; color:#a3a3a3;
  font-size:12px; margin-top:2px;}
.mait-row {display:flex; margin:8px 0;}
.mait-row.me {justify-content:flex-end;}
.mait-bub {max-width:78%; padding:10px 14px; border-radius:14px;
  line-height:1.6; font-size:14.5px; color:#171717;}
.mait-row.bot .mait-bub {background:#fff; border:1px solid #e5e5e5;
  border-top-left-radius:4px;}
.mait-row.me .mait-bub {background:#111; color:#fff;
  border-top-right-radius:4px;}
.mait-note {font-size:12.5px; color:#737373; text-align:center;
  margin:8px 0;}
.mait-case {background:#f5f5f5 !important; border:1px solid #d4d4d4 !important;}
.mait-warn {background:#fff !important; border:1px solid #a3a3a3 !important;
  color:#404040 !important;}
.mait-q {font-size:15px; font-weight:600; color:#111; margin:12px 4px 6px;}
.mait-wait {color:#737373; font-size:13.5px; padding:10px 4px;}
.mait-opt {background:#fff !important; border:1px solid #e5e5e5 !important;
  border-radius:12px !important; text-align:left !important;
  font-size:14px !important; color:#171717 !important;
  margin:3px 0 !important; box-shadow:none !important;}
.mait-opt:hover {background:#f5f5f5 !important;}
.mait-rec {background:#f5f5f5 !important; border:2px solid #111 !important;
  color:#111 !important; font-weight:700 !important;}
.mait-chip {background:#fff !important; border:1px solid #d4d4d4 !important;
  border-radius:999px !important; font-size:13px !important;
  color:#404040 !important; margin:2px 3px !important;
  box-shadow:none !important;}
.mait-chip:hover {background:#f5f5f5 !important;}
.mait-send {background:#111 !important; color:#fff !important;
  border-radius:10px !important;}
</style>
"""


def _md(text):
    """간단한 마크다운 → HTML (굵게, 줄바꿈)."""
    t = _html.escape(text or "")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return t.replace("\n", "<br>")

# ---------- 상담 진행 ----------
INTAKE = [
    ("status",
     "안녕하세요! 근로계약서 상담을 도와드릴 마이티예요 😊\n"
     "먼저 몇 가지만 여쭤볼게요. 지금 어떤 상황이세요?",
     ["학생이에요 (알바 중)", "취업 준비 중이에요",
      "회사에 다니고 있어요", "기타"], None),
    ("stage",
     "계약서는 지금 어떤 상태인가요?",
     ["아직 서명 전이에요", "이미 서명했어요",
      "일은 하는데 계약서를 못 받았어요"], None),
    ("concern",
     "가장 걱정되는 부분은 뭐예요?",
     ["전체적으로 봐 주세요", "돈 (시급·월급·주휴수당)",
      "일하는 시간·쉬는 시간", "그만두거나 잘릴 때"], 0),
]

CHIPS = [
    ("🧒 더 쉽게", "easy"),
    ("📚 비슷한 사례", "case"),
    ("💬 사장님께 할 말", "boss"),
    ("🏁 상담 끝내기", "end"),
]

# 한글로 쳐도 알아듣는 말
KEYWORDS = [
    ("easy", ("쉽게", "어려워", "무슨 말", "이해가 안")),
    ("case", ("사례", "판례", "비슷한")),
    ("boss", ("사장님께", "뭐라고 말", "어떻게 말")),
]


END_WORDS = ("끝", "종료", "그만", "상담 끝", "끝내기", "그만할게요")


class MaitApp:
    def __init__(self, bot, contract=None, check_kwargs=None):
        self.bot = bot
        self.raw_contract = contract or ""
        self.check_kwargs = check_kwargs or {"workers": 2}
        self.profile = {}
        self.step = 0
        self.report = ""
        self.history = []
        self.last_bot = ""
        self.topic = ""
        self.choices = []
        self.busy = False
        self.msgs = []
        self.blocked = False      # 사용량 소진 등으로 AI를 더 부르지 않음
        self.last_error = None    # 개발자 확인용 원래 오류

        self.log = W.HTML()
        self.panel = W.VBox()
        self.box = W.Text(
            placeholder="여기에 편하게 써 주세요 (번호만 써도 돼요)",
            layout=W.Layout(width="78%"),
        )
        self.send = W.Button(description="보내기")
        self.send.add_class("mait-send")
        self.send.on_click(lambda _b: self._on_type())
        self.box.on_submit(lambda _w: self._on_type())

    # ===== 화면 =====
    def show(self):
        display(HTML(STYLE))
        head = W.HTML(
            '<div class="mait-head">근로 MaiT 상담'
            '<small>청년 근로자를 위한 근로계약 상담</small></div>'
        )
        display(W.VBox(
            [head, self.log, self.panel,
             W.HBox([self.box, self.send])],
            layout=W.Layout(max_width="720px"),
        ))
        self._note("대화 내용 속 이름·전화번호 같은 개인정보는 "
                   "자동으로 가려서 AI에 보내요.")
        if self.raw_contract.strip():
            lines = [l for l in self.raw_contract.splitlines()
                     if l.strip()]
            first = lines[0].strip()[:30] if lines else ""
            self._note(f"📄 위에서 올린 계약서를 받았어요: {first} "
                       f"(총 {len(self.raw_contract):,}자)\n"
                       "몇 가지만 여쭤본 뒤에 같이 살펴볼게요.")
        else:
            self._note("📄 아직 올린 계약서가 없어요. 5번 셀에서 "
                       "올리면 계약서도 함께 살펴볼 수 있어요.")
        self._ask_intake()

    def _render(self):
        parts = ['<div class="mait-log">'] + self.msgs + ["</div>"]
        self.log.value = "".join(parts)

    def _bot(self, text, cls=""):
        self.msgs.append(
            f'<div class="mait-row bot"><div class="mait-bub {cls}">'
            f"{_md(text)}</div></div>"
        )
        self._render()

    def _me(self, text):
        self.msgs.append(
            '<div class="mait-row me"><div class="mait-bub">'
            f"{_md(text)}</div></div>"
        )
        self._render()

    def _note(self, text):
        self.msgs.append(f'<div class="mait-note">{_md(text)}</div>')
        self._render()

    def _wait(self, text="마이티가 입력 중이에요…"):
        self.panel.children = [
            W.HTML(f'<div class="mait-wait">💬 {text}</div>')
        ]

    def _options(self, options, rec=None, chips=True, title=""):
        """options: 보여 줄 답 목록, rec: 추천 번호"""
        self.choices = list(options)
        rows = []
        if title:
            rows.append(W.HTML(f'<div class="mait-q">{_md(title)}</div>'))
        for i, label in enumerate(options):
            tag = "   · 추천" if i == rec else ""
            b = W.Button(
                description=f"{i + 1}   {label}{tag}",
                layout=W.Layout(width="100%", height="42px"),
            )
            b.add_class("mait-opt")
            if i == rec:
                b.add_class("mait-rec")
            b.on_click(lambda _b, t=label: self._on_answer(t))
            rows.append(b)
        if chips:
            cs = []
            for label, act in CHIPS:
                c = W.Button(description=label,
                             layout=W.Layout(width="auto"))
                c.add_class("mait-chip")
                c.on_click(lambda _b, a=act, l=label: self._do(a, l))
                cs.append(c)
            rows.append(W.HBox(cs, layout=W.Layout(flex_flow="row wrap")))
        self.panel.children = rows

    def _fail(self, e):
        """오류를 쉬운 말로 보여 줌. 사용량 소진이면 AI 호출을 멈춤."""
        self.last_error = e
        msg, kind = friendly_error(e)
        if kind in ("quota", "auth"):
            self.blocked = True
        self._bot(msg, cls="mait-warn")
        return kind

    def _blocked_reply(self):
        self._bot(QUOTA_MSG if self.last_error is None or
                  friendly_error(self.last_error)[1] == "quota"
                  else friendly_error(self.last_error)[0],
                  cls="mait-warn")
        self.panel.children = [self._end_button()]

    def _end_button(self):
        b = W.Button(description="🏁 상담 끝내기",
                     layout=W.Layout(width="auto"))
        b.add_class("mait-chip")
        b.on_click(lambda _b: self._do("end", "상담 끝내기"))
        return b

    # ===== 입력 처리 =====
    def _on_type(self):
        text = self.box.value.strip()
        self.box.value = ""
        if not text or self.busy:
            return
        # 번호만 쓰면 지금 보이는 버튼을 누른 것으로
        if text.isdigit() and 1 <= int(text) <= len(self.choices):
            return self._on_answer(self.choices[int(text) - 1])
        # 끝내기는 정확히 그 말일 때만
        if text in END_WORDS and self.step >= len(INTAKE):
            return self._do("end", text)
        # 짧은 한글 명령은 기능으로
        if len(text) <= 12 and self.step >= len(INTAKE):
            for act, words in KEYWORDS:
                if any(w in text for w in words):
                    return self._do(act, text)
        self._on_answer(text)

    def _on_answer(self, text):
        if self.busy:
            return
        safe, found = mask_pii(text)
        self._me(safe)
        if found:
            self._note(mask_notice(found))
        if self.step < len(INTAKE):
            key = INTAKE[self.step][0]
            self.profile[key] = safe
            self.step += 1
            if self.step < len(INTAKE):
                return self._ask_intake()
            return self._start_review()
        self._talk(safe)

    def _ask_intake(self):
        _key, q, opts, rec = INTAKE[self.step]
        self._bot(q)
        self._options(opts, rec, chips=False)

    # ===== 계약서 점검 =====
    def _start_review(self):
        self.busy = True
        if not self.raw_contract.strip():
            self._bot("계약서가 아직 없어요. 계약서 없이도 상황을 "
                      "듣고 같이 정리해 볼게요.")
        else:
            masked, found = mask_pii(self.raw_contract)
            if found:
                self._note(mask_notice(found))
            self._bot("좋아요, 이제 계약서를 꼼꼼히 볼게요. "
                      "1분 정도 걸릴 수 있어요 ⏳")
            self._wait("계약서를 살펴보는 중이에요…")
            try:
                self.report = self.bot.check_contract(
                    masked, **self.check_kwargs) or ""
            except Exception as e:
                self.report = ""
                self.busy = False
                if self._fail(e) in ("quota", "auth"):
                    self.panel.children = [self._end_button()]
                    return
        self.busy = False
        first = ("점검 결과 중 내가 걱정하는 부분과 관련된 핵심 "
                 "문제만 1~3개, 한 줄씩 알려 줘. 그다음 내 상황을 "
                 "더 알기 위한 질문을 하나 해 줘.")
        self._talk(first, show_user=False)

    # ===== 대화 =====
    def _context(self):
        p = self.profile
        ctx = (f"[사용자 상황] 신분: {p.get('status', '모름')} / "
               f"계약서: {p.get('stage', '모름')} / "
               f"걱정: {p.get('concern', '모름')}\n")
        if self.report:
            ctx += "[점검 결과]\n" + self.report[:4000] + "\n"
        return ctx

    def _talk(self, user_text, show_user=True):
        if self.blocked:
            return self._blocked_reply()
        self.busy = True
        self._wait()
        msgs = list(self.history[-6:])
        msgs.append({"role": "user",
                     "content": self._context() + "\n[사용자] " + user_text})
        try:
            raw = _chat(self.bot, COUNSEL_SYSTEM, msgs, 700)
        except Exception as e:
            self.busy = False
            kind = self._fail(e)
            if kind in ("quota", "auth"):
                self.panel.children = [self._end_button()]
            else:
                self._options(self.choices or ["다시 시도할게요"], 0)
            return
        d = _parse(raw)
        msg = d.get("message", "").strip() or "다시 한번 말씀해 주시겠어요?"
        self.history += [{"role": "user", "content": user_text},
                         {"role": "assistant", "content": msg}]
        self.last_bot = msg
        self.topic = d.get("topic") or self.topic
        self._bot(msg)
        opts = [c for c in d.get("choices", []) if c][:4]
        if not opts:
            opts = ["더 자세히 알려 주세요", "다른 부분도 궁금해요"]
        rec = d.get("recommended", 0)
        rec = rec if isinstance(rec, int) and 0 <= rec < len(opts) else 0
        self.busy = False
        self._options(opts, rec)

    # ===== 버튼 기능 =====
    def _do(self, act, label):
        if self.busy:
            return
        if act == "end":
            self._me(label)
            self._bot("상담을 마칠게요. 서명 전에 궁금한 게 또 생기면 "
                      "언제든 다시 찾아와 주세요 👋")
            self.panel.children = []
            return
        self._me(label)
        if self.blocked:
            return self._blocked_reply()
        self.busy = True
        self._wait()
        ctx = self._context()
        base = ctx + "\n[직전 상담 답변]\n" + (self.last_bot or "(없음)")
        try:
            if act == "easy":
                out = _chat(self.bot, EASY_SYSTEM,
                            [{"role": "user", "content": base}], 400)
                self._bot(out.strip() or "조금 뒤에 다시 눌러 주세요.")
            elif act == "boss":
                out = _chat(self.bot, BOSS_SYSTEM,
                            [{"role": "user", "content": base}], 400)
                self._bot(out.strip() or "조금 뒤에 다시 눌러 주세요.")
            elif act == "case":
                q = " ".join([self.topic, self.last_bot])[:300]
                cases = find_cases(self.bot, q)
                if not cases:
                    self._bot("비슷한 사례를 찾지 못했어요. "
                              "다른 주제로 다시 물어봐 주세요.")
                else:
                    src = "\n\n".join(
                        f"[사례 {i + 1} | {c['id']}]\n{c['text']}"
                        for i, c in enumerate(cases))
                    out = _chat(self.bot, CASE_SYSTEM,
                                [{"role": "user", "content":
                                  base + "\n\n[사례]\n" + src}], 500)
                    self._bot(out.strip() or "사례를 정리하지 못했어요.",
                              cls="mait-case")
        except Exception as e:
            self.busy = False
            if self._fail(e) in ("quota", "auth"):
                self.panel.children = [self._end_button()]
                return
        self.busy = False
        self._options(self.choices or ["다른 부분도 궁금해요"], 0)


def launch(bot, contract=None, **check_kwargs):
    app = MaitApp(bot, contract, check_kwargs or None)
    app.show()
    return app
