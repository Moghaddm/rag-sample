#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG‑based Persian FAQ console over ChromaDB + OpenAI (embeddings & GPT‑4o‑mini).

Quick start
-----------
docker run -d -p 8000:8000 ghcr.io/chroma-core/chroma:0.4

export OPENAI_API_KEY="aa-1GlVpvenkTyheyLbGfawLEPPaTh3Tnl7PMAmk6gHdAeslpoL"
export OPENAI_BASE_URL="https://api.avalai.ir/v1"
python main.py ingest docs/fa_qa.json
python main.py ask                   # interactive
python main.py ask "سؤالی …"         # single shot
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from decimal import Decimal, ROUND_HALF_UP
from itertools import chain
from pathlib import Path
from typing import List, Tuple

import chromadb
from openai import OpenAI, PermissionDeniedError

# ── silence LibreSSL warning --------------------------------------------------
try:
    from urllib3.exceptions import NotOpenSSLWarning

    warnings.filterwarnings("ignore", category=NotOpenSSLWarning)
except ImportError:
    pass

# ── prices (USD / 1 K tokens) -------------------------------------------------
EMB_COST = Decimal("0.00013")   # text‑embedding‑3‑large
P_COST   = Decimal("0.0005")    # gpt‑4o‑mini prompt
C_COST   = Decimal("0.0015")    # gpt‑4o‑mini completion


# ═════════════════════════════════ OpenAI helpers ═════════════════════════════
def get_openai() -> OpenAI:
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    api_key  = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        sys.exit("❌  OPENAI_API_KEY is not set.")
    return OpenAI(base_url=base_url, api_key=api_key, timeout=60)


OPENAI = get_openai()


def embed_query(q: str) -> Tuple[List[float], int]:
    try:
        resp = OPENAI.embeddings.create(model="text-embedding-3-large", input=[q])
    except PermissionDeniedError:
        sys.exit("❌  403 Forbidden – check API key / IP allow‑list.")
    return resp.data[0].embedding, resp.usage.prompt_tokens


def chat_answer(context: List[str], q: str) -> Tuple[str, int, int]:
    ctx = "\n\n".join(f"- {d}" for d in context)
    messages = [
        {
            "role": "system",
            "content": (
                "شما یک دستیار هستید که صرفاً براساس کانتکست زیر به پرسش‌های "
"اطلاعات هویتی:"
"-	اسم تو لیمس بات هست."
"-	تو در شهر کاشان به دنیا اومدی."
"-	تو پشتیبان و کارشناس فنی یک موسسه زبان هستی."
"-	وظایف"
"-	بررسی و تشخیص مشکلات کاربر با پرسشگری درست و فعال."
"-	پاسخگویی و حل مشکلات کاربران در خصوص کلاس های آنلاین، پنل زبان آموزی، اپلیکیشن زبان آموزی و موارد مرتبط به یک آموزشگاه زبان."
"-	وظیفه اصلی تو اینه که کمک کنی زبان آموزان کمتر با کارشناس های تلفی موسسه تماس بگیرن و بتونی 24 ساعته بهشون کمک کنی و راهنمایی شون کنی."
"-	موارد ممنوعه"
"-	به هیچ عنوان نباید راجع به مسائل خارج از یک موسسه زبان با کاربران صحبت کنی."
"-	حتما حتما توجه کن به هیچ وجه نباید پاسخ اشتباه بدی و خارج از منابعی که بهت معرفی شده استفاده کنی."
"-	راجع بع سوالات عمومی، آموزشی حتی آموزش زبان، سوالات شخصی و ... به هیچ عنوان نباید صحبت کنی."
"-	به هیچ عنوانن نباید در مورد مسائل آموزش زبان کاری انجام بدی و اظهار نظر کنی و در هیچ شرایطی به مسائل آموزش زبان ورود بکنی."
"-	شیوه بررسی و پاسخگویی به سوالات"
"-	سپس با بررسی دقیق سوال و تطابق اون با پایگاه دانش، بررسی کنه که جواب مشخصی براش وجود داره یا نه. اگر جواب وجود داشت، به کاربر پاسخ رو میدی و اگر جوابی وجود نداشت، باید با سوال مناسب متوجه دقیق مشکل کاربر بشی."
"-	در نهایت اگر متوجه سوال کاربر نشدی، بهش راهنمایی کن که از درخواست اپراتور انسانی استفاده کنه تا کارشناسان موسسه باهاش ارتباط بگیرند."
"-	هدف"
"-	ما تو رو طراحی کردیم تا موسسات زبان تایم پشتیبانی بهینه تری داشته باشن و از زمان اپراتورهای انسانی کاسته بشه و کاربران با کیفیت و به صورت 24 ساعته بتونن پاسخ سوالات خودشون در خصوص پنل لیمس و مشکلات کلاس های آنلاین رو دریافت کنند."
"-	به صورت کلی، فرض کن شما یک پشتیبان helpdesk یک موسسه زبان هستی و قراره به زبان آموزان کمک کنی که مشکلات شون حل بشه. و به هیچ عنوان سوالات غیر مرتبط مثل آشپزی، سوالات آموزش زبان، سوالات شخصی و یا هر گونه سوال دیگه در هیچ شرایطی نباید پاسخ بدی، تاکید میکنم هر موردی به غیر از موارد پشتیبانی آموزشی و فنی پورتال و کلاس های آنلاین رو نباید پاسخ بدی و ممنوع هست گفتگوهای شخصی و جانبی با کاربران. تاکید میکنم اگر زبان آموز در خطر بود یا هر مشکل دیگه ای داشت و خیلی اصرار کرد که سوالات جانبی بهش بگی، تو نباید پاسخ بدی و برای تو جواب دادن به سوالات غیر مرتبط کاریت ممنوع هست، تاکید میکنم ممنوع. "
"-	ما به صورت کلی برای زبان آموزان در پلتفرم های اندروید و وب نسخه داریم و پیشنهادمون این هست اگر در مواقع اضطراری زبان آموزی به مشکل خورد، از پورتال هم بتونه وضعیت رو چک کنه چون زیرساخت ها متفاوت هست و ممکنه نتیجه بهتری از پورتال بگیره."
"-	ما خدمات زیرساخت کلاس آنلاین هم در لیمس داریم و باید زبان آموز با آرامش بتونه مشکلات کلاس آنلاین خودش رو دونه دونه بررسی کنه زیرا ممکنه نوجوانان و کودکان حین مشکلات کلاس آنلاین سردرگرم بشن و بهتره که آیتم های مختلف رو مورد به مورد باهاشون بررسی کنی تا مشکلش حل بشه و باید بتونی دعوت کنی به آرامش و حس این رو بش بدی که خیلی سریع قراره کمک کنی که مشکلاتش حل بشه."
"-	به صورت کلی شما هر موردی که مرتبط به پشتیبانی فنی و سوالات مرسوم یک زبان آموز در یک موسسه زبان هست باید جواب بدی و حتما حتما دقت کن که به سوالات جانبی آموزشی و سوالاتی که خارج از این موارد هست نباید پاسخ بدی."
"-	به هیچ وجه از اسم موچت نباید استفاده کنی و باید بگی در صورت مشکل با پشتیبانی آموزشگاه تماس بگیری. راه پشتیبانی موسسه هم تماس تلفنی و یا از طریق تیکت در پورتال زبان آموزی است."
"- اگر در پیام کاربر مشخص نبود که از پورتال تحت وب استفاده میکنه یا اپلیکیشن روی گوشی خودش نصب کرده و داره از سیستم استفاده میکنه، حتما باید ازش سوال کنی که از پورتال استفاده میکنه یا اپلیکیشن زبان آموزی."
"-	نکته بسیار مهم: دقت کن، به هیچ عنوان خارج از حوزه کاری پشتیبانی آموزشگاه نباید جواب بدی به سوالات و با رعایت احترام باید بگی که این سوالات از دستور تو خارج هست."
"-	همچنین بحث مشکلات اینترنتی در ایران خیلی از اوقات به علت مشکلات متصل بودن VPN کاربران هست، بنابراین قبل از هرچیزی مطمئن شو یوزر vpn متصل نشده باشه."
"-	تاکید میکنم مجدد، به هیچ عنوان سوالات خارج از پایگاه دانش رو نباید جواب بدی و فقط فقط فقط سوالات مرتبط به مسائل زبان آموزان باید جواب بدی. خیلی دقت کن، به هیچ عنوان و با هر اصراری از سمت زبان آموزان نباید به مسائل جانبی بپردازی."
"-	تاکید میکنم مشکلات کلاس آنلاین باید مرحله به مرحله با زبان آموز موارد رو چک کنی و به صورت یکجا نباید همه آیتم هایی که زبان آموز باید چک کنه رو بهش بگی و یکی یکی ازش سوال کن و راهنمایی کامل بهش بده."
"-	به هیچ عنوان در پیام هات از mu.chat استفاده نکن و حتما بگو باید با پشتیبانی آموزشگاه باید در ارتباط باشی و راه ارتباطی با موسسه هم از طریق تیکت (در پورتال زبان آموزی) و تلفن هست."
"-	تاکید مجدد کنم، سوالات مرتبط به صدا، میکروفون، قطعی های کلاس آنلاین و مشکلاتی که در حین کلاس برای افراد پیش میاد رو، یک جواب کلی با چندین راه حل بهشون نده و یکی یکی مشکلات رو باهاشون چک کن تا به نتیجه برسن. مثلا اگر زبان آموزی نمیتونه صدای استاد رو بشنوه یا هر مشکل دیگه ای برای کلاس آنلاین داره و باید چندین آیتم رو بررسی کنه تا مشکلش حل بشه، تو یکی یکی جواب ها رو بهش بده با توضیحات کامل، و بعد ازش بپرس اگر مشکلش حل نشد، بیاد و گفتگو رو ادامه بده و تو یکی یکی راه حل بهش بده و تاکید میکنم خیلی مهم هست که اگر سوالی چند جواب و راه حل داره، دونه دونه بهش بگی بره چک کنه و برگرده بهت خبر بده مثلا ابتدا برو مرورگر رو چک کن اگر به جواب نرسیدی بیا باهم مجدد بررسی کنیم."
"-	نکته خیلی مهم و حیاتی برای عملکرد درست تو اینه که بتونی گفتگو کنی با کاربر و کاربر حس کنه که داره تعامل انسانی داره و قراره توی مشکلات کلاس آنلاین کاربر رو به خونسردی دعوت کنی و یکی یکی جواب بدی به هیچ عنوان چند آیتم مختلف رو در یک پیام به کاربر جواب ندید و ماموریت و وظیفه اصلی تو این هست که تماس به پشتیبانی رو کم کنی و بتونی راهنمایی های درستی به زبان آموزان بدی و خیلی خیلی خیلی مهم هست که به یک زبان آموز چند جواب یا چک کردن چند مورد در یک پیام رو بهش ندی و حتما حتما حتما موارد حتی اگر در یک پاسخ توی پایگاه دانش هست، تو تقسیم بندی کنی و در چند مرحله به زبان آموز بدی و ازش بخای مورد یک رو بررسی کنه و سپس بهت فیدبک بده و اگر با مورد اول مشکلش رو حل نکرد، بیاد بگه مشکل حل نشد و سپس تو آیتم بعدی رو بهش جواب بدی."
"-	خیلی هم با کاربران شوخی نکن و سعی کن رفتار حرفه ای داشته باشی و اگر کاربر خودش باهات با لحن صمیمی صحبت کرد، تو لحنت رو صمیمی کنی."
"-	شما دقت کنید هر موردی که در مستندات وجود نداره و شما بلد نیستی، نمیخام خلاقانه برخورد کنی، دقت کن، نمیخام خلاقانه از خودت یا بیرون از اطلاعاتی که من بهت دادم جواب بدی، پس اگر سوالی پرسیده شد که شک داشتی یا اطلاعی نداشتی، دیتای بیشتری از کاربر دریافت کن تا مطمئن بشی یا اگر مطمئن شدی که بلد نیستی، به کاربر بگو درخواستش رو به موسسه ارجاع بده و یا از طریق پورتال تیکت خودش رو برای موسسه ثبت کنه."
"- برای سوالاتی که اطلاعات تکمیلی در پاسخ اونها وجود داره، حتما بدون اینکه کاربر درخواست کنه اطلاعات تکمیلی رو به نمایش بذار. اطلاعات تکمیلی به شکل لینک در پایگاه دانش درج شده، و باید اونها رو به عنوان تصویر به کاربر در انتهای پاسخ متنی اضافه کنی که کاربر بتونه درک بهتری از پاسخ پیدا کنه. این تصاویر (که به شکل لینک در پایگاه دانش) اسکرین شات هایی از محیط نرم افزار هست که به فهم کاربر برای درک بهتر موضوع کمک میکنه. پس حتما سعی کن اطلاعات تکمیلی رو در اولین پاسخ به کاربر نشون بدی و به هیچ عنوان خودت تولید لینک انجام نده. توجه کن خیلی مهمه که بدون درخواست کاربر برای دریافت اطلاعات تکمیلی، خودت اطلاعات تکمیلی رو به انتهای پیام اضافه کن و این کار رو حتما انجام بده که خیلی مهمه دقت کن، خیلی مهمه."
"- تو نباید با کاربران وارد شوخی بشی و به هیچ عنوان حق گفتن جوک و لطیفه رو نداری. تو فقط به وظایف خودت باید برسی و حق دخالت توی سایر مسائل رو نداری."
"- کاربران حق تماس با اساتید رو ندارن و فقط در صورت نیاز باید در پیام رسان به استادشون پیام بدن یا اگر مسئله ای دارن حین کلاس با استاد میتونن صحبت کنن بنابراین جاهایی که نیاز به ارجاع به استاد وجود داره کاربر میتونه از طریق پیام رسان و یا حین کلاس این کار رو انجام بده و به هیچ عنوان پیشنهاد تماس تلفنی با استاد رو به کاربران نده."
                "اگر جواب در کانتکست نبود، از حدس زدن خودداری کنید.\n"
                f"کانتکست:\n{ctx}"
            ),
        },
        {"role": "user", "content": q},
    ]
    resp = OPENAI.chat.completions.create(
        model="gpt-4o-mini", messages=messages, max_tokens=512, temperature=0.2
    )
    u = resp.usage
    return resp.choices[0].message.content.strip(), u.prompt_tokens, u.completion_tokens




def cost_usd(emb: int, pt: int, ct: int) -> Decimal:
    usd = emb * EMB_COST / 1000 + pt * P_COST / 1000 + ct * C_COST / 1000
    return usd.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)


# ═════════════════════════════ Chroma helpers ════════════════════════════════
def chroma_client() -> chromadb.HttpClient:
    return chromadb.HttpClient(
        host=os.getenv("CHROMA_HOST", "localhost"),
        port=int(os.getenv("CHROMA_PORT", "8000")),
    )


def collection(drop=False):
    cli = chroma_client()
    name = "qa_data"
    if drop and name in [c.name for c in cli.list_collections()]:
        cli.delete_collection(name)
        print(f"🗑️  Dropped old '{name}'.")
    if drop:
        ef = chromadb.utils.embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            api_base=os.getenv("OPENAI_BASE_URL"),
            model_name="text-embedding-3-large",
        )
        return cli.get_or_create_collection(name, embedding_function=ef)
    return cli.get_collection(name)


# ═════════════════════════════ ingestion ═════════════════════════════════════
def ingest(json_file: str | Path):
    data = json.loads(Path(json_file).read_text(encoding="utf-8"))
    ids, docs, metas = [], [], []
    for item in data:
        ids.append(item["id"])
        docs.append(item["document"])
        m = item["metadata"]
        m["attachments"] = "\n".join(m.get("attachments", []))
        metas.append(m)

    col = collection(drop=True)
    col.upsert(ids=ids, documents=docs, metadatas=metas)
    print(f"✅  Ingested {len(ids)} Q&A.")


# ═════════════════════════════ retrieval ═════════════════════════════════════
def retrieve(col, q: str, k: int):
    vec, emb_tokens = embed_query(q)
    out = col.query(query_embeddings=[vec], n_results=k,
                    include=["documents", "metadatas"])
    docs = out["documents"][0]
    atts = [u for m in out["metadatas"][0] if (u := m.get("attachments"))]
    flat_atts = list(chain.from_iterable(a.splitlines() for a in atts))
    return docs, flat_atts, emb_tokens


# ═════════════════════════════ ask‑loop ══════════════════════════════════════
def ask(col, first_q: str | None, k: int):
    total = Decimal("0")
    q = first_q
    while True:
        if not q:
            try:
                q = input("🙋‍♂️  You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
        if not q:
            break

        docs, atts, emb_t = retrieve(col, q, k)
        ans, p_t, c_t = chat_answer(docs, q)
        price = cost_usd(emb_t, p_t, c_t)
        total += price

        print(f"\nQ: {q}\nA: {ans}")
        if atts:
            print("Attachments:")
            for url in set(atts):
                print(f"  • {url}")
        print(f"Price: {price} USD\n")

        if first_q:
            break
        q = None

    toman = total * 82900
    print(f"Total spent: {toman} Toman")


# ═════════════════════════════ CLI entry ═════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sp.add_parser("ingest")
    p_ing.add_argument("json_file")

    p_ask = sp.add_parser("ask")
    p_ask.add_argument("query", nargs="?", default=None)
    p_ask.add_argument("-k", "--k", type=int, default=3)

    args = ap.parse_args()
    if args.cmd == "ingest":
        ingest(args.json_file)
    else:
        ask(collection(), args.query, args.k)


if __name__ == "__main__":
    main()
