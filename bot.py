"""Telegram-бот «Павильон в жарком климате» на модели Gemma."""

import html
import logging
import os
import random
import re
import time

from dotenv import load_dotenv
from telegram import InlineKeyboardButton as Btn
from telegram import InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

import prompts as P
from images import ImageGenerator
from llm import make_client

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
PROVIDER = os.getenv("LLM_PROVIDER", "gemma").lower()  # gemma или deepseek
KEYS = {"gemma": os.getenv("GOOGLE_API_KEY", ""), "deepseek": os.getenv("DEEPSEEK_API_KEY", "")}
MODELS = {"gemma": os.getenv("GEMMA_MODEL", "gemma-4-26b-a4b-it"),
          "deepseek": os.getenv("DEEPSEEK_MODEL", "deepseek-chat")}

logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("pavilion_bot")

llm = make_client(PROVIDER, KEYS, MODELS, P.SYSTEM_PROMPT)
images = ImageGenerator(os.getenv("POLLINATIONS_TOKEN", ""))

INTRO = (
    "🏛 <b>Задание:</b> тебе нужно спроектировать павильон в жарком климате. "
    "Выбери материалы для фасада.\n\n"
    "Экспериментируй со стеклом, бетоном, деревом, металлом, камнем и современными композитами. "
    "Я объясню, как каждый материал влияет на <b>внешний вид, конструкцию, освещение, "
    "тепловые характеристики и стоимость</b>.\n\n"
    "🔀 Соединяй два материала — и получай идеи необычных фасадов.\n"
    "✍️ Или просто напиши мне свой вопрос или идею.\n\n"
    "Текущий климат: {climate}"
)


# ---------- состояние пользователя ----------

def state(ctx: ContextTypes.DEFAULT_TYPE) -> dict:
    ud = ctx.user_data
    ud.setdefault("climate", "dry")
    ud.setdefault("explored", [])  # что исследовал пользователь — для итогового проекта
    ud.setdefault("chat", [])  # короткая история свободного диалога
    return ud


def climate_text(ud: dict) -> str:
    if ud["climate"] == "custom":
        return f"климат города/места «{ud.get('custom_climate', '')}» в жаркое время года (учти его реальные условия)"
    return P.CLIMATES[ud["climate"]]


def climate_name(ud: dict) -> str:
    if ud["climate"] == "custom":
        return f"📍 {ud.get('custom_climate', '')}"
    return P.CLIMATE_NAMES[ud["climate"]]


def mat(key: str) -> str:
    name, emoji = P.MATERIALS[key]
    return f"{emoji} {name}"


# ---------- клавиатуры ----------

def main_menu() -> InlineKeyboardMarkup:
    keys = list(P.MATERIALS)
    rows = [[Btn(mat(k), callback_data=f"mat:{k}") for k in keys[i:i + 2]] for i in range(0, len(keys), 2)]
    rows += [
        [Btn("🔀 Соединить два материала", callback_data="combo")],
        [Btn("🎲 Удиви меня", callback_data="surprise"), Btn("📊 Сравнить все", callback_data="compare")],
        [Btn("🌍 Сменить климат", callback_data="climate"), Btn("🏛 Мой проект", callback_data="project")],
    ]
    return InlineKeyboardMarkup(rows)


def materials_kb(prefix: str, exclude: str | None = None) -> InlineKeyboardMarkup:
    keys = [k for k in P.MATERIALS if k != exclude]
    rows = [[Btn(mat(k), callback_data=f"{prefix}{k}") for k in keys[i:i + 2]] for i in range(0, len(keys), 2)]
    rows.append([Btn("⬅️ Меню", callback_data="menu")])
    return InlineKeyboardMarkup(rows)


def after_kb(extra: list[Btn] | None = None) -> InlineKeyboardMarkup:
    rows = [extra] if extra else []
    rows.append([Btn("⬅️ Меню", callback_data="menu")])
    return InlineKeyboardMarkup(rows)


# ---------- вывод ответа модели ----------

def to_html(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"^#{1,6}\s*(.+)$", r"<b>\1</b>", text, flags=re.M)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text, flags=re.S)
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)\*(?!\w)", r"<i>\1</i>", text)
    text = re.sub(r"^\s*[*-]\s+", "• ", text, flags=re.M)
    return text


def split_text(text: str, limit: int = 3500) -> list[str]:
    chunks, cur = [], ""
    for para in text.split("\n"):
        if len(cur) + len(para) + 1 > limit and cur:
            chunks.append(cur)
            cur = ""
        cur += para + "\n"
    if cur.strip():
        chunks.append(cur)
    return chunks


def preview(text: str) -> str:
    """Черновой вид во время печати — без разметки, чтобы незакрытые ** не ломали сообщение."""
    return re.sub(r"^#{1,6}\s*", "", text.replace("**", ""), flags=re.M).strip()


async def safe_edit(msg, text: str, html_mode: bool = False, kb=None):
    try:
        if html_mode:
            await msg.edit_text(to_html(text), parse_mode=ParseMode.HTML, reply_markup=kb)
        else:
            await msg.edit_text(text, reply_markup=kb)
    except BadRequest as e:
        if "not modified" in str(e):
            return
        if html_mode:  # HTML не распарсился — показываем как есть
            await msg.edit_text(preview(text), reply_markup=kb)
        else:
            log.warning("edit: %s", e)


async def ask_and_send(update: Update, ctx, prompt: str, kb: InlineKeyboardMarkup,
                       history: list[dict] | None = None) -> str | None:
    """Отправляет запрос модели и печатает ответ в Telegram по мере генерации."""
    chat_id = update.effective_chat.id
    await ctx.bot.send_chat_action(chat_id, ChatAction.TYPING)
    msg = await ctx.bot.send_message(chat_id, "⏳ Думаю над фасадом…")
    text, start, last_edit = "", 0, 0.0
    try:
        async for piece in llm.stream(prompt, history):
            text += piece
            now = time.monotonic()
            if now - last_edit < 1.2:
                continue
            last_edit = now
            cur = text[start:]
            if len(cur) > 3500:  # сообщение заполнено — закрываем его и начинаем новое
                cut = cur.rfind("\n", 0, 3500)
                cut = cut if cut > 0 else 3500
                await safe_edit(msg, cur[:cut], html_mode=True)
                start += cut
                msg = await ctx.bot.send_message(chat_id, "…")
            elif preview(cur):
                await safe_edit(msg, preview(cur) + " ▌")
    except Exception:  # noqa: BLE001
        log.exception("Ошибка модели")
        if not text.strip():
            await safe_edit(msg, "⚠️ Модель сейчас недоступна, попробуй ещё раз через минуту.", kb=after_kb())
            return None
        text += "\n\n⚠️ Ответ прервался."

    if not text.strip():
        await safe_edit(msg, "⚠️ Модель вернула пустой ответ, попробуй ещё раз.", kb=after_kb())
        return None
    chunks = split_text(text[start:])
    for i, chunk in enumerate(chunks):
        markup = kb if i == len(chunks) - 1 else None
        if i > 0:
            msg = await ctx.bot.send_message(chat_id, "…")
        await safe_edit(msg, chunk, html_mode=True, kb=markup)
    return text


def remember(ud: dict, item: str):
    ud["explored"].append(item)
    ud["explored"] = ud["explored"][-15:]


# ---------- команды ----------

async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    ud = state(ctx)
    await update.effective_message.reply_text(
        INTRO.format(climate=climate_name(ud)),
        parse_mode=ParseMode.HTML,
        reply_markup=main_menu(),
    )


async def help_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Команды:\n"
        "/start — главное меню\n"
        "/materials — выбрать материал\n"
        "/combo — соединить два материала\n"
        "/surprise — творческий вызов\n"
        "/compare — сравнить все материалы\n"
        "/climate — сменить климат\n"
        "/project — собрать итоговый проект\n"
        "/reset — начать проект заново\n\n"
        "Или просто напиши свой вопрос."
    )


async def reset(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    ctx.user_data.clear()
    await update.message.reply_text("🧹 Проект очищен. Начнём заново!", reply_markup=main_menu())


async def materials_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Выбери материал фасада:", reply_markup=materials_kb("mat:"))


async def combo_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🔀 Выбери <b>первый</b> материал:", parse_mode=ParseMode.HTML,
                                    reply_markup=materials_kb("c1:"))


async def climate_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text("🌍 В каком климате стоит павильон?", reply_markup=climate_kb())


def climate_kb() -> InlineKeyboardMarkup:
    items = list(P.CLIMATE_NAMES.items())
    rows = [[Btn(name, callback_data=f"cl:{k}") for k, name in items[i:i + 2]] for i in range(0, len(items), 2)]
    rows.append([Btn("📍 Свой город или место", callback_data="cl_custom")])
    rows.append([Btn("⬅️ Меню", callback_data="menu")])
    return InlineKeyboardMarkup(rows)


# ---------- картинки фасада ----------

DRAW_BTN = Btn("🎨 Нарисовать фасад", callback_data="draw")


async def do_draw(update, ctx, design: str | None = None):
    ud = state(ctx)
    chat_id = update.effective_chat.id
    design = design or ud.get("last_design")
    if not design:
        await ctx.bot.send_message(chat_id, "Сначала выбери материал или комбинацию — потом я нарисую фасад. "
                                            "Или напиши: /draw описание фасада", reply_markup=main_menu())
        return
    if ud.get("drawing"):
        await ctx.bot.send_message(chat_id, "🎨 Я уже рисую твой фасад, подожди немного…")
        return
    ud["drawing"] = True
    msg = await ctx.bot.send_message(chat_id, "🎨 Придумываю композицию…")
    try:
        prompt_en = (await llm.complete(P.image_prompt_request(design, climate_text(ud)))).strip().strip('"«»')
        log.info("Промпт картинки: %s", prompt_en)
        wait = images.wait_time()
        note = f" Бесплатный генератор рисует по одной картинке, ждать ~{wait + 15} с." if wait else ""
        await safe_edit(msg, "🖌 Рисую фасад…" + note)
        await ctx.bot.send_chat_action(chat_id, ChatAction.UPLOAD_PHOTO)
        photo = await images.generate(prompt_en)
    except Exception:  # noqa: BLE001
        log.exception("Ошибка генерации картинки")
        await safe_edit(msg, "⚠️ Не получилось нарисовать, попробуй ещё раз через минуту.",
                        kb=after_kb([DRAW_BTN]))
        return
    finally:
        ud["drawing"] = False
    await msg.delete()
    await ctx.bot.send_photo(chat_id, photo, caption="🎨 Так может выглядеть твой фасад (эскиз от нейросети)",
                             reply_markup=after_kb([Btn("🔁 Другой вариант", callback_data="draw")]))


async def draw_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = " ".join(ctx.args).strip()
    await do_draw(update, ctx, text or None)


async def design_answer(update, ctx, prompt: str, extra: list[Btn], history=None) -> str | None:
    """Ответ с концепцией фасада: запоминаем его, чтобы потом нарисовать."""
    answer = await ask_and_send(update, ctx, prompt, after_kb([DRAW_BTN] + extra), history)
    if answer:
        state(ctx)["last_design"] = answer
    return answer


# ---------- действия ----------

async def do_material(update, ctx, key):
    ud = state(ctx)
    remember(ud, f"материал «{P.MATERIALS[key][0]}»")
    await design_answer(update, ctx, P.material_prompt(P.MATERIALS[key][0], climate_text(ud)),
                        [Btn(f"🔀 + ещё материал", callback_data=f"c1:{key}")])


async def do_combo(update, ctx, k1, k2):
    ud = state(ctx)
    n1, n2 = P.MATERIALS[k1][0], P.MATERIALS[k2][0]
    remember(ud, f"комбинация «{n1} + {n2}»")
    await design_answer(update, ctx, P.combo_prompt(n1, n2, climate_text(ud)),
                        [Btn("🔀 Другая пара", callback_data="combo")])


async def do_project(update, ctx):
    ud = state(ctx)
    await design_answer(update, ctx, P.project_prompt(ud["explored"], climate_text(ud)),
                        [Btn("🧹 Заново", callback_data="reset")])


async def do_surprise(update, ctx):
    ud = state(ctx)
    k1, k2 = random.sample(list(P.MATERIALS), 2)
    n1, n2 = P.MATERIALS[k1][0], P.MATERIALS[k2][0]
    twist = random.choice(P.TWISTS)
    await ctx.bot.send_message(update.effective_chat.id,
                               f"🎲 Вызов: <b>{n1} + {n2}</b>\nУсловие: <i>{twist}</i>",
                               parse_mode=ParseMode.HTML)
    remember(ud, f"вызов «{n1} + {n2}», условие: {twist}")
    answer = await design_answer(update, ctx, P.surprise_prompt(n1, n2, climate_text(ud), twist),
                                 [Btn("🎲 Ещё вызов", callback_data="surprise")])
    if answer:  # чтобы можно было ответить на вопрос-задание в свободном диалоге
        ud["chat"] = [{"role": "user", "text": P.surprise_prompt(n1, n2, climate_text(ud), twist)},
                      {"role": "model", "text": answer}]


async def on_button(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    data = q.data
    ud = state(ctx)

    if data == "menu":
        await q.message.reply_text(INTRO.format(climate=climate_name(ud)),
                                   parse_mode=ParseMode.HTML, reply_markup=main_menu())
    elif data.startswith("mat:"):
        await do_material(update, ctx, data[4:])
    elif data == "combo":
        await q.message.reply_text("🔀 Выбери <b>первый</b> материал:", parse_mode=ParseMode.HTML,
                                   reply_markup=materials_kb("c1:"))
    elif data.startswith("c1:"):
        k1 = data[3:]
        await q.message.reply_text(f"{mat(k1)} + … Выбери <b>второй</b> материал:", parse_mode=ParseMode.HTML,
                                   reply_markup=materials_kb(f"c2:{k1}:", exclude=k1))
    elif data.startswith("c2:"):
        _, k1, k2 = data.split(":")
        await do_combo(update, ctx, k1, k2)
    elif data == "surprise":
        await do_surprise(update, ctx)
    elif data == "compare":
        await ask_and_send(update, ctx, P.compare_prompt(climate_text(ud)), after_kb())
    elif data == "climate":
        await q.message.reply_text("🌍 В каком климате стоит павильон?", reply_markup=climate_kb())
    elif data.startswith("cl:"):
        ud["climate"] = data[3:]
        await q.message.reply_text(f"✅ Климат: {climate_name(ud)}", reply_markup=main_menu())
    elif data == "cl_custom":
        ud["await_city"] = True
        await q.message.reply_text("📍 Напиши город или место, где стоит павильон (например: Туркестан, Дубай, Сингапур):")
    elif data == "project":
        await do_project(update, ctx)
    elif data == "draw":
        await do_draw(update, ctx)
    elif data == "reset":
        ctx.user_data.clear()
        await q.message.reply_text("🧹 Проект очищен. Начнём заново!", reply_markup=main_menu())


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    ud = state(ctx)
    question = update.message.text
    if ud.pop("await_city", False):
        ud["climate"], ud["custom_climate"] = "custom", question.strip()[:60]
        await update.message.reply_text(f"✅ Климат: {climate_name(ud)}", reply_markup=main_menu())
        return
    prompt = P.free_prompt(question, climate_text(ud))
    answer = await design_answer(update, ctx, prompt, [], history=ud["chat"])
    if answer:
        remember(ud, f"вопрос: {question[:120]}")
        ud["chat"] = (ud["chat"] + [{"role": "user", "text": prompt}, {"role": "model", "text": answer}])[-6:]


async def on_startup(app: Application):
    await app.bot.set_my_commands([
        ("start", "Главное меню"),
        ("materials", "Выбрать материал"),
        ("combo", "Соединить два материала"),
        ("surprise", "Творческий вызов"),
        ("compare", "Сравнить все материалы"),
        ("climate", "Сменить климат"),
        ("project", "Собрать итоговый проект"),
        ("draw", "Нарисовать фасад"),
        ("reset", "Начать заново"),
        ("help", "Помощь"),
    ])


async def on_shutdown(app: Application):
    await llm.close()
    await images.close()


def main():
    if not TELEGRAM_TOKEN or TELEGRAM_TOKEN.startswith("PASTE"):
        raise SystemExit("Укажи TELEGRAM_BOT_TOKEN в файле .env (получить у @BotFather)")
    if not KEYS.get(PROVIDER):
        raise SystemExit(f"Укажи API-ключ для провайдера {PROVIDER} в файле .env")

    app = Application.builder().token(TELEGRAM_TOKEN).concurrent_updates(True).post_init(on_startup).post_shutdown(on_shutdown).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler("materials", materials_cmd))
    app.add_handler(CommandHandler("combo", combo_cmd))
    app.add_handler(CommandHandler("climate", climate_cmd))
    app.add_handler(CommandHandler("surprise", lambda u, c: do_surprise(u, c)))
    app.add_handler(CommandHandler("compare", lambda u, c: ask_and_send(u, c, P.compare_prompt(climate_text(state(c))), after_kb())))
    app.add_handler(CommandHandler("project", lambda u, c: do_project(u, c)))
    app.add_handler(CommandHandler("draw", draw_cmd))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    log.info("Бот запущен: %s / %s", llm.name, llm.model)
    app.run_polling()


if __name__ == "__main__":
    main()
