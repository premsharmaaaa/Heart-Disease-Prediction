"""Run once:  python add_hindi.py   (updates app.py, keeps a backup)"""
from pathlib import Path

app = Path("app.py")
code = original = app.read_text(encoding="utf-8")

if "import i18n" in code:
    raise SystemExit("app.py already has the translation.")


def replace(old, new):
    global code
    if code.count(old) != 1:
        raise SystemExit(f"Nothing changed. Could not find exactly once: {old!r}")
    code = code.replace(old, new)


replace("import streamlit as st\n",
        "import streamlit as st\nimport i18n\n\ni18n.install()\n")

replace("with st.sidebar:\n",
        'with st.sidebar:\n    st.radio("Language / भाषा", ["English", "हिन्दी"],\n'
        '             horizontal=True, key="lang")\n\n')

replace('        "heart attack",\n',
        '        "heart attack",\n'
        '        "दिल का दौरा",\n        "हार्ट अटैक",\n'
        '        "सीने में दर्द",\n        "सीने में तेज दर्द",\n'
        '        "सांस नहीं",\n        "साँस नहीं",\n')

replace("- Use simple language.\n",
        "- Use simple language.\n- {i18n.reply_rule()}\n")

Path("app_english_backup.py").write_text(original, encoding="utf-8")
app.write_text(code, encoding="utf-8")
print("Done. Now run: streamlit run app.py")