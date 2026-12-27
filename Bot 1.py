from datetime import datetime
import base64
import io
import json
import os
import random
import sys
import time
import wave
import requests

try:
    import numpy as np
    import sounddevice as sd
    from scipy.io import wavfile  # noqa: F401
    HAS_AUDIO_REC = True
except ImportError:
    np = None
    sd = None
    wavfile = None
    HAS_AUDIO_REC = False


class ChatBot:
    TIMEOUT = 30
    DEBUG = False  # True - показувати «сиру» JSON-відповідь
    COMMANDS = {
        "exit": ["вихід", "exit", "q", "quit"],
        "joke": ["жарт", "joke"],
        "hello": ["привіт", "hello", "добрий день", "добрий вечір"],
        "persona": ["персона", "роль", "режим", "persona"],
        "voice": ["голос", "voice", "мікрофон"],
    }

    def __init__(
        self,
        name: str = "Райм",
        user_file: str = "user_name.json",
        log_file: str = "api_log.txt",
        voice_enabled: bool = True,
        voice_lang: str = "uk-UA",
        silence_limit_sec: float = 5.0,
        max_speech_sec: float = 10.0,
        sample_rate: int = 16000,
        voice_wav_file: str = "last_voice.wav",
    ):
        self.USER_FILE = user_file
        self.LOG_FILE = log_file
        self.name = name
        self.voice_enabled = voice_enabled
        self.voice_lang = voice_lang
        self.silence_limit_sec = silence_limit_sec
        self.max_speech_sec = max_speech_sec
        self.sample_rate = sample_rate
        self.voice_wav_file = voice_wav_file

        self.PERSONAS = {
            "друг": (
                f"Ти — {self.name}, дружній AI-помічник для підлітків 14–15 років. "
                "Говориш тепло, на «ти», відповідаєш у 2–3 реченнях."
            ),
            "тренер": (
                f"Ти — {self.name}, енергійний тренер. Мотивуєш коротко й чітко, "
                "використовуєш спортивні порівняння, до 3 речень."
            ),
            "пірат": (
                f"Ти — {self.name}, веселий пірат-капітан. Говориш із морськими жартами, "
                "але пояснюєш правильно, до 3 речень."
            ),
        }
        self.persona = "друг"
        self.user_name = "Ти"
        self.history = []  # {"role": "user"/"model", "parts": [{"text": ...}]}

        self.jokes = [
            "-Чому програмісти плутають Гелловін і Різдво? – Бо Oct 31 == Dec 25.",
            "Програміст заходить у бар, замовляє 1 кухоль пива, 0 кухлів пива, 999999999 кухлів пива, -1 кухоль пива, і запитує, де тут туалет? Бар згорає.",
            "У коді немає багів — є лише незадокументовані фічі, які раптово активуються під час демонстрації проєкту.",
            "Коли код працює з першого разу без жодної помилки у Visual Studio, стає ще страшніше, ніж коли вилітає 50 червоних попереджень.",
        ]
        self.commands = self.COMMANDS
        self.USER = {
            "name": self.user_name,
            "favorite": None,
            "visits": 1,
            "notes": [],
            "persona": self.persona,
        }
        self.user = self.USER
        self.requests = requests
        self.API_BASE = "https://generativelanguage.googleapis.com"
        self.API_KEY = ""
        self.MODEL = "gemini-3.5-flash-lite"
        print(f"Hello! My name is {self.name}. Звертайся, якщо тобі щось потрібно.")

    def _wav_bytes_from_pcm(self, audio_np) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_np.tobytes())
        return buf.getvalue()

    def _build_params(self) -> dict[str, str] | None:
        key = self.API_KEY.strip()
        if key.startswith("AIza"):
            return {"key": key}
        return None

    def _recognize_wav_google(self, wav_bytes: bytes) -> str:
        if not self.API_KEY:
            print(f"{self.name}: Немає GEMINI_API_KEY у .env. Перемикаю на текст.")
            self.voice_enabled = False
            return ""

        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
        url = f"{self.API_BASE}/v1beta/models/{self.MODEL}:generateContent"
        headers = self._build_headers()
        params = self._build_params()
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"Розпізнай мову з цього аудіо ({self.voice_lang}). "
                                "Поверни ТІЛЬКИ розпізнаний текст без зайвих слів і лапок."
                            )
                        },
                        {
                            "inlineData": {
                                "mimeType": "audio/wav",
                                "data": audio_b64,
                            }
                        },
                    ],
                }
            ]
        }

        resp = self.requests.post(
            url, headers=headers, params=params, json=body, timeout=self.TIMEOUT
        )
        try:
            data = resp.json()
        except ValueError:
            data = {}

        tokens = self._extract_tokens(data) if isinstance(data, dict) else "n/a"
        self.log_api_call(resp.status_code, self.MODEL, tokens, "stt_audio")

        if resp.status_code in (401, 403):
            msg = self.explain_error(resp, data if isinstance(data, dict) else None)
            print(f"{self.name}: {msg} Перемикаю на ручний ввід.")
            self.voice_enabled = False
            return ""

        resp.raise_for_status()

        try:
            return self.extract_text(data).strip().lower()
        except (KeyError, IndexError, TypeError):
            return ""

    def listen(self) -> str:
        if not HAS_AUDIO_REC:
            print(
                f"{self.name}: Не встановлено sounddevice/numpy/scipy. "
                "Виконай: pip install sounddevice numpy scipy"
            )
            return input("Ти: ").strip().lower()

        block_sec = 0.25
        block_frames = int(self.sample_rate * block_sec)
        speech_threshold = 450.0  # поріг гучності для визначення мови
        hangover_sec = 1.2  # пауза після мови до зупинки

        chunks = []
        spoke = False
        speech_start_time = None
        last_voice_time = None
        start_time = time.monotonic()

        print(
            f"{self.name}: Слухаю... (тиша: {self.silence_limit_sec:.0f} с, "
            f"мова: до {self.max_speech_sec:.0f} с)"
        )

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=block_frames,
            ) as stream:
                while True:
                    data, _ = stream.read(block_frames)
                    pcm = np.asarray(data, dtype=np.int16).reshape(-1)
                    chunks.append(pcm)

                    now = time.monotonic()
                    rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))

                    if rms >= speech_threshold:
                        if not spoke:
                            spoke = True
                            speech_start_time = now
                            print(
                                f"{self.name}: Чую мову, записую "
                                f"(до {self.max_speech_sec:.0f} с)..."
                            )
                        last_voice_time = now

                    if not spoke:
                        if (now - start_time) >= self.silence_limit_sec:
                            print(
                                f"{self.name}: Тиша {self.silence_limit_sec:.0f} с "
                                "— запис завершено."
                            )
                            return ""
                    else:
                        if (now - speech_start_time) >= self.max_speech_sec:
                            print(
                                f"{self.name}: Досягнуто ліміт "
                                f"{self.max_speech_sec:.0f} с."
                            )
                            break
                        if (
                            last_voice_time is not None
                            and (now - last_voice_time) >= hangover_sec
                        ):
                            break
        except Exception as exc:
            print(f"{self.name}: Помилка мікрофона ({exc}). Введи текст:")
            return input("Ти: ").strip().lower()

        audio_np = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        if audio_np.size == 0:
            return ""

        wav_bytes = self._wav_bytes_from_pcm(audio_np)
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            wav_path = os.path.join(base_dir, self.voice_wav_file)
            if wavfile is not None:
                wavfile.write(wav_path, self.sample_rate, audio_np)
            else:
                with open(wav_path, "wb") as f:
                    f.write(wav_bytes)
        except OSError:
            pass

        try:
            text = self._recognize_wav_google(wav_bytes)
        except Exception as exc:
            print(f"{self.name}: Помилка розпізнавання мови ({exc}).")
            return ""

        if not text:
            if self.voice_enabled:
                print(f"{self.name}: Не розпізнав мову, спробуй ще раз.")
            return ""

        print(f"Ти (голос): {text}")
        return text

    def load_env(self, path: str = ".env") -> None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        env_path = path if os.path.isabs(path) else os.path.join(base_dir, path)
        if not os.path.exists(env_path):
            return
        with open(env_path, "r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    clean_key = key.strip()
                    clean_val = value.strip().strip('"').strip("'")
                    if clean_val:
                        os.environ[clean_key] = clean_val

    def ask_ai_mock(self, prompt: str) -> str:
        return "(тестова відповідь) Я зараз без мережі, але уяви, що я відповів."

    def explain_error(self, response, data: dict | None = None) -> str:
        code = response.status_code
        api_msg = ""
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            api_msg = data["error"].get("message", "").strip()

        if code in (400, 401, 403):
            base = "Проблема з ключем API або доступом. Перевір ключ у .env."
        elif code == 404:
            base = "Модель не знайдено. Перевір GEMINI_MODEL у файлі .env."
        elif code == 429:
            base = "Ліміт запитів вичерпано навіть після 2 повторів. Зачекай хвилину й повтори."
        else:
            base = f"Сервер повернув помилку {code}."

        return f"{base} ({api_msg})" if api_msg else base

    def extract_text(self, data: dict) -> str:
        candidates = data.get("candidates") or []
        parts = candidates[0]["content"]["parts"]
        texts = [p["text"] for p in parts if isinstance(p, dict) and "text" in p]
        if not texts:
            raise KeyError("No text in parts")
        return "\n".join(texts)

    def _extract_tokens(self, data: dict) -> int | str:
        usage = data.get("usageMetadata") or {}
        total = usage.get("totalTokenCount")
        if total is not None:
            return total
        prompt_t = usage.get("promptTokenCount")
        cand_t = usage.get("candidatesTokenCount")
        if prompt_t is not None or cand_t is not None:
            return (prompt_t or 0) + (cand_t or 0)
        return "n/a"

    def log_api_call(
        self, status_code: int | str, model: str, tokens: int | str, note: str = ""
    ) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        suffix = f" ({note})" if note else ""
        line = (
            f"{timestamp} | status={status_code} | model={model} "
            f"| tokens={tokens}{suffix}\n"
        )
        with open(self.LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = self.API_KEY.strip()
        if key.startswith("AQ."):
            headers["Authorization"] = f"Bearer {key}"
        elif key.startswith("AIza"):
            headers["x-goog-api-key"] = key
        else:
            headers["x-goog-api-key"] = key
        return headers

    def ask_ai(self, prompt: str) -> str:
        if not self.API_KEY:
            self.log_api_call("MOCK", self.MODEL, 0, "no_api_key")
            return self.ask_ai_mock(prompt)

        persona_text = self.PERSONAS.get(self.persona, self.PERSONAS["друг"])
        url = f"{self.API_BASE}/v1beta/models/{self.MODEL}:generateContent"
        headers = self._build_headers()
        params = self._build_params()
        request_history = self.history + [
            {"role": "user", "parts": [{"text": prompt}]}
        ]
        body = {
            "systemInstruction": {"parts": [{"text": persona_text}]},
            "contents": request_history,
        }

        max_retries_429 = 2
        retry_delay_sec = 3

        for attempt in range(max_retries_429 + 1):
            try:
                response = self.requests.post(
                    url,
                    headers=headers,
                    params=params,
                    json=body,
                    timeout=self.TIMEOUT,
                )
            except self.requests.RequestException as exc:
                self.log_api_call("ERR", self.MODEL, "n/a", f"attempt={attempt + 1}")
                return f"Помилка мережі: {exc}"

            try:
                data = response.json()
            except ValueError:
                data = {}

            tokens = self._extract_tokens(data) if isinstance(data, dict) else "n/a"
            self.log_api_call(
                response.status_code,
                self.MODEL,
                tokens,
                f"attempt={attempt + 1}",
            )

            if self.DEBUG and isinstance(data, dict):
                print(json.dumps(data, ensure_ascii=False, indent=2))

            if response.status_code == 429:
                if attempt < max_retries_429:
                    print(
                        f"{self.name}: Отримав 429, повторю через {retry_delay_sec} с "
                        f"(спроба {attempt + 1}/{max_retries_429})..."
                    )
                    time.sleep(retry_delay_sec)
                    continue
                return self.explain_error(
                    response, data if isinstance(data, dict) else None
                )

            if response.status_code != 200:
                return self.explain_error(
                    response, data if isinstance(data, dict) else None
                )

            try:
                answer = self.extract_text(data)
            except (KeyError, IndexError, TypeError):
                return "Модель не повернула текст. Спробуй інакше."

            self.history = request_history + [
                {"role": "model", "parts": [{"text": answer}]}
            ]
            return answer

        return self.explain_error(type("Resp", (), {"status_code": 429})())

    def test_limit_key_retry(self) -> str:
        orig_key = self.API_KEY
        orig_post = self.requests.post
        calls = {"count": 0}

        class FakeResponse:
            def __init__(self, status_code: int, payload: dict):
                self.status_code = status_code
                self._payload = payload

            def json(self):
                return self._payload

        def fake_post(*args, **kwargs):
            calls["count"] += 1
            return FakeResponse(
                429,
                {
                    "error": {"code": 429, "message": "Rate limit exceeded"},
                    "usageMetadata": {"totalTokenCount": 0},
                },
            )

        self.API_KEY = "LIMIT_KEY"
        self.requests.post = fake_post
        try:
            message = self.ask_ai("тест ліміту")
        finally:
            self.API_KEY = orig_key
            self.requests.post = orig_post

        print(
            f"Перевірка LIMIT_KEY: всього запитів={calls['count']} "
            f"(1 первинний + {calls['count'] - 1} повтори) -> {message}"
        )
        return message

    def analyze(self, user_text: str) -> str:
        text = user_text.lower().strip()
        for command, words in self.commands.items():
            for word in words:
                if word in text:
                    return command
        return "unknown"

    def do_greetings(self) -> None:
        print(f"{self.name}: Привіт!")

    def do_joke(self) -> None:
        print(f"{self.name}: {random.choice(self.jokes)}")

    def do_exit(self) -> None:
        print(f"{self.name}: До зустрічі!")

    def toggle_voice(self, user_text: str = "") -> None:
        if "вимк" in user_text or "off" in user_text:
            self.voice_enabled = False
        elif "увімк" in user_text or "вкл" in user_text or "on" in user_text:
            self.voice_enabled = True
        else:
            self.voice_enabled = not self.voice_enabled
        status = "увімкнено" if self.voice_enabled else "вимкнено"
        print(f"{self.name}: Запис голосу {status}.")

    def change_persona(self, user_text: str = "") -> None:
        text = user_text.lower().strip()
        for persona_name in self.PERSONAS:
            if persona_name in text:
                self.persona = persona_name
                self.USER["persona"] = self.persona
                self.save_user()
                print(
                    f"{self.name}: Готово! Тепер мій стиль спілкування — «{self.persona}»."
                )
                return

        available = ", ".join(self.PERSONAS.keys())
        print(f"{self.name}: Доступні ролі: {available}. (Зараз: {self.persona})")
        choice = input("Яку роль обираєш? ").strip().lower()

        if choice in self.PERSONAS:
            self.persona = choice
            self.USER["persona"] = self.persona
            self.save_user()
            print(f"{self.name}: Супер! Тепер я — «{self.persona}».")
        else:
            print(
                f"{self.name}: Такої ролі немає. Залишаюсь у режимі «{self.persona}»."
            )

    def get_response(self, user_text: str) -> str:
        command = self.analyze(user_text)
        if command == "joke":
            self.do_joke()
        elif command == "hello":
            self.do_greetings()
        elif command == "persona":
            self.change_persona(user_text)
        elif command == "voice":
            self.toggle_voice(user_text)
        elif command == "exit":
            self.do_exit()
            return "exit"
        elif command == "unknown":
            print(f"{self.name}: Ой, я тебе не зрозумів. Запитаю у Gemini.")
            answer = self.ask_ai(user_text)
            source = (
                f"Gemini ({self.MODEL})"
                if self.API_KEY
                else f"{self.name} (офлайн)"
            )
            print(f"{source}: {answer}")
        return command

    def load_user(self):
        if not os.path.exists(self.USER_FILE):
            return None
        try:
            with open(self.USER_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return None

    def save_user(self) -> None:
        with open(self.USER_FILE, "w", encoding="utf-8") as f:
            json.dump(self.USER, f, ensure_ascii=False, indent=2)

    def first_meeting(self) -> None:
        print(f"Привіт, здається, ми ще не знайомі. Мене звати {self.name}. А тебе?")
        user_name = input("Напиши тільки ім'я: ").strip()
        if user_name:
            self.USER["name"] = user_name
            self.user_name = user_name
        self.USER["persona"] = self.persona
        self.USER["visits"] = 1
        self.save_user()
        print(f"Приємно познайомитися, {self.USER['name']}. Я це запам'ятаю.")

    def main(self) -> None:
        self.load_env()
        self.API_BASE = os.environ.get(
            "GEMINI_API_BASE", "https://generativelanguage.googleapis.com"
        ).rstrip("/")
        self.API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
        self.MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

        if "--no-voice" in sys.argv:
            self.voice_enabled = False
        elif "--voice" in sys.argv:
            self.voice_enabled = True

        if "--test-limit" in sys.argv or self.API_KEY == "LIMIT_KEY":
            self.test_limit_key_retry()
            if "--test-limit" in sys.argv:
                return

        self.loaded = self.load_user()
        if self.loaded is None:
            self.first_meeting()
        else:
            self.USER.update(self.loaded)
            self.user_name = self.USER.get("name", self.user_name)
            self.USER["visits"] = self.USER.get("visits", 0) + 1
            saved_persona = self.USER.get("persona", "друг")
            self.persona = saved_persona if saved_persona in self.PERSONAS else "друг"
            self.USER["persona"] = self.persona
            self.save_user()
            print(
                f"Вітаю тебе {self.USER['name']}! Візит №{self.USER['visits']} "
                f"(Роль: {self.persona})"
            )

        while True:
            if self.voice_enabled:
                user_text = self.listen()
            else:
                user_text = input("Ти: ").strip().lower()
            if not user_text:
                continue
            result = self.get_response(user_text)
            if result == "exit":
                break


if __name__ == "__main__":
    chat_bot = ChatBot()
    chat_bot.main()